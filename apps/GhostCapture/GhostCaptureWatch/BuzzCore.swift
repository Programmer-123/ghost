import Foundation

// The buzz test's brain: when the racket is back, which swing gets a buzz, and the log of both.
// Foundation only and free of clocks and threads, so services/buzz/tests/test_swift.py can compile it
// on any machine and check it sample by sample against the Python reference (services/buzz/plan.py
// and watcher.py). Those two files say why every number here is what it is; change them together.

// MARK: - The log (watch.json, key "buzz"; services/buzz/trials.py reads it)

struct BuzzLog: Codable {
    static let schemaVersion = "ghost-buzz/1"

    var schema = BuzzLog.schemaVersion
    var mode: String  // "test", or "check" for the bench recording
    var haptic: String  // the WKHapticType's name
    var seed: String?  // 64 bits in hex: makes the same list of draws again
    var pose: [Double]?  // the racket-back position, g; nil when it was never learned
    var poseFrom: String?  // "this recording", or the id of the one it was learned in
    var learnHits = 0
    var trials: [BuzzTrial] = []
    var checks: [BuzzPlay] = []
    var note = "Times are seconds_elapsed. buzz_called_s is when the app asked for the buzz; the wrist feels it later."
}

/// One swing that got a draw: every time the racket went back once the position was known.
struct BuzzTrial: Codable {
    var index: Int
    var arm: String
    var delayMs: Int
    var readyS: Double  // the sample that made it ready
    var readySeenS: Double  // when the app had worked that out
    var swingS: Double?
    var contactS: Double?
    var closed = "stopped"  // "contact", "no_contact", or "stopped" when the recording ended first
    var buzzPlannedS: Double?
    var buzzCalledS: Double?
    var buzzReturnedS: Double?
    var appState: String?
}

/// One buzz of the bench check.
struct BuzzPlay: Codable {
    var haptic: String
    var calledS: Double
    var returnedS: Double
    var appState: String
}

// MARK: - The draw

struct SplitMix64 {
    private var state: UInt64
    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

/// The list of draws a seed gives: ten at a time, 4 early, 4 silent and 2 late in a random order.
struct BuzzPlan {
    static let early = "early", silent = "silent", late = "late"
    static let group = [early, early, early, early, silent, silent, silent, silent, late, late]
    static let maxDelayMs: UInt64 = 300

    private var rng: SplitMix64
    private var lines: [(arm: String, delayMs: Int)] = []

    init(seed: UInt64) { rng = SplitMix64(seed: seed) }

    mutating func line(_ index: Int) -> (arm: String, delayMs: Int) {
        while lines.count <= index {
            var arms = Self.group
            for i in stride(from: arms.count - 1, to: 0, by: -1) {
                arms.swapAt(i, Int(rng.next() % UInt64(i + 1)))
            }
            for arm in arms { lines.append((arm, Int(rng.next() % (Self.maxDelayMs + 1)))) }
        }
        return lines[index]
    }
}

// MARK: - The live swing watcher

struct BuzzVec: Equatable {
    var x = 0.0, y = 0.0, z = 0.0
    var length: Double { (x * x + y * y + z * z).squareRoot() }
    static func - (a: BuzzVec, b: BuzzVec) -> BuzzVec { BuzzVec(x: a.x - b.x, y: a.y - b.y, z: a.z - b.z) }

    static func mean(_ vs: ArraySlice<BuzzVec>) -> BuzzVec {
        var m = BuzzVec()
        for v in vs {
            m.x += v.x
            m.y += v.y
            m.z += v.z
        }
        let n = Double(vs.count)
        return BuzzVec(x: m.x / n, y: m.y / n, z: m.z / n)
    }

    static func median(_ vs: [BuzzVec]) -> BuzzVec {
        func mid(_ xs: [Double]) -> Double {
            let s = xs.sorted()
            let m = s.count / 2
            return s.count % 2 == 1 ? s[m] : (s[m - 1] + s[m]) / 2
        }
        return BuzzVec(x: mid(vs.map(\.x)), y: mid(vs.map(\.y)), z: mid(vs.map(\.z)))
    }
}

/// watcher.py's Watcher, line by line. It reads the total acceleration (user + gravity, g) and nothing else.
struct SwingWatcher {
    enum Kind: String { case ready, swing, contact, noContact = "no_contact", learned, learnHit = "learn_hit" }
    struct Event {
        var kind: Kind
        var t: Double
    }

    static let meanN = 10
    static let jumpG = 3.0
    static let beforeN = 15, beforeG = 6.0
    static let searchN = 20
    static let refractoryN = 50
    static let learnK = 8, learnFrom = 60, learnTo = 41, learnClose = 5
    static let nearG = 0.35
    static let holdN = 5
    static let leaveN = 30
    static let swingG = 2.5, swingN = 2
    static let waitS = 2.5
    static let keep = learnFrom + searchN + 2

    private(set) var pose: BuzzVec?
    private(set) var learned: [BuzzVec] = []
    private var s: [BuzzVec] = []
    private var mags: [Double] = []
    private var search: (jump: Double, ago: Int, t: Double)?
    private var left = 0
    private var sinceContact = refractoryN
    private var hold = 0
    private var away = leaveN
    private var fast = 0
    private var readyT: Double?
    private var swung = false

    init(pose: BuzzVec? = nil) { self.pose = pose }

    mutating func push(t: Double, _ v: BuzzVec) -> [Event] {
        var out: [Event] = []
        let mag = v.length
        let jump = s.last.map { (v - $0).length } ?? 0
        let before = mags.suffix(Self.beforeN).max() ?? 0
        s.append(v)
        mags.append(mag)
        if s.count > Self.keep {
            s.removeFirst()
            mags.removeFirst()
        }
        sinceContact += 1

        let contact = findContact(t, jump, before)
        guard let pose else {
            if let contact { learn(contact, &out) }
            return out
        }

        if let contact, let r = readyT, contact.t >= r {
            if !swung { out.append(Event(kind: .swing, t: contact.t)) }
            out.append(Event(kind: .contact, t: contact.t))
            close()
        } else if let r = readyT, t - r > Self.waitS, search == nil {
            out.append(Event(kind: .noContact, t: t))
            close()
        }

        if readyT != nil, !swung {
            fast = mag >= Self.swingG ? fast + 1 : 0
            if fast >= Self.swingN {
                swung = true
                out.append(Event(kind: .swing, t: t))
            }
        }

        if s.count >= Self.meanN {
            if (BuzzVec.mean(s.suffix(Self.meanN)) - pose).length <= Self.nearG {
                hold += 1
                if hold >= Self.holdN, readyT == nil, away >= Self.leaveN {
                    readyT = t
                    swung = false
                    fast = 0
                    away = 0
                    out.append(Event(kind: .ready, t: t))
                } else if readyT == nil, away < Self.leaveN {
                    away = 0
                }
            } else {
                hold = 0
                if readyT == nil, away < Self.leaveN { away += 1 }
            }
        }
        return out
    }

    private mutating func close() {
        readyT = nil
        hold = 0
        away = 0
    }

    /// (samples since the contact, its time), once: searchN samples after the search opened.
    private mutating func findContact(_ t: Double, _ jump: Double, _ before: Double) -> (ago: Int, t: Double)? {
        guard let best = search else {
            if jump >= Self.jumpG, before > Self.beforeG, sinceContact > Self.refractoryN {
                search = (jump, 0, t)
                left = Self.searchN
            }
            return nil
        }
        let now = jump > best.jump ? (jump: jump, ago: 0, t: t) : (jump: best.jump, ago: best.ago + 1, t: best.t)
        search = now
        left -= 1
        if left > 0 { return nil }
        search = nil
        sinceContact = now.ago
        return (now.ago, now.t)
    }

    private mutating func learn(_ contact: (ago: Int, t: Double), _ out: inout [Event]) {
        let end = s.count - 1 - contact.ago
        guard end - Self.learnFrom >= 0 else { return }
        learned.append(BuzzVec.mean(s[(end - Self.learnFrom)...(end - Self.learnTo)]))
        out.append(Event(kind: .learnHit, t: contact.t))
        guard learned.count >= Self.learnK else { return }
        let p = BuzzVec.median(learned)
        if learned.filter({ ($0 - p).length <= Self.nearG }).count >= Self.learnClose {
            pose = p
            away = 0
            out.append(Event(kind: .learned, t: contact.t))
        } else {
            learned.removeFirst()
        }
    }
}

// MARK: - One block of the test

/// The watcher, the draw and the log together. Feed it every sample; it answers with the buzz to play, if any.
struct BuzzTest {
    struct Order: Equatable {
        var index: Int
        var at: Double  // seconds_elapsed
    }

    private(set) var log: BuzzLog
    private var watcher: SwingWatcher
    private var plan: BuzzPlan

    init(haptic: String, seed: UInt64, pose: BuzzVec?, poseFrom: String?) {
        log = BuzzLog(mode: "test", haptic: haptic, seed: String(seed, radix: 16),
                      pose: pose.map { [$0.x, $0.y, $0.z] }, poseFrom: pose == nil ? nil : poseFrom)
        watcher = SwingWatcher(pose: pose)
        plan = BuzzPlan(seed: seed)
    }

    var learnedPose: BuzzVec? { watcher.pose }

    /// `now` is when the app got to this sample, on the same clock.
    mutating func sample(t: Double, now: Double, _ s: BuzzVec) -> Order? {
        var order: Order?
        for e in watcher.push(t: t, s) {
            let last = log.trials.count - 1
            switch e.kind {
            case .learnHit:
                log.learnHits += 1
            case .learned:
                log.pose = watcher.pose.map { [$0.x, $0.y, $0.z] }
                log.poseFrom = "this recording"
            case .ready:
                let index = log.trials.count
                let line = plan.line(index)
                log.trials.append(BuzzTrial(index: index, arm: line.arm, delayMs: line.delayMs, readyS: e.t, readySeenS: now))
                if line.arm == BuzzPlan.early { order = Order(index: index, at: e.t + Double(line.delayMs) / 1000) }
            case .swing:
                log.trials[last].swingS = e.t
                if log.trials[last].arm == BuzzPlan.late { order = Order(index: last, at: now) }
            case .contact:
                log.trials[last].contactS = e.t
                log.trials[last].closed = e.kind.rawValue
            case .noContact:
                log.trials[last].closed = e.kind.rawValue
            }
        }
        if let order { log.trials[order.index].buzzPlannedS = order.at }
        return order
    }

    mutating func played(_ index: Int, called: Double, returned: Double, appState: String) {
        log.trials[index].buzzCalledS = called
        log.trials[index].buzzReturnedS = returned
        log.trials[index].appState = appState
    }
}
