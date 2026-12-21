import Foundation
import WatchKit

/// Plays the buzz test's buzzes and keeps its log. One per recording; nothing here runs unless "Buzz test" or
/// "Buzz check" was tapped. What to play and when is BuzzCore's business (services/buzz/plan.py says why).
///
/// watchOS plays a haptic with the wrist down only while a workout session runs, so WatchRecorder starts a test
/// only with the squash workout on.
final class BuzzRunner {
    /// The kinds the bench check compares. The first is the default.
    static let haptics: [(name: String, type: WKHapticType)] = [
        ("notification", .notification), ("start", .start), ("click", .click),
    ]
    static let checksPerKind = 8

    private let lock = NSLock()
    private var test: BuzzTest?  // samples come on the motion queue, plays on the main thread: only under `lock`
    private var check: BuzzLog?
    private let haptic: WKHapticType
    private let uptimeZero: Double
    private var stopped = false  // main thread only

    /// A block of the test. `pose` is the racket-back position from an earlier block, or nil to learn it first.
    init(haptic: String, pose: BuzzVec?, poseFrom: String?, uptimeZero: Double) {
        self.haptic = Self.type(haptic)
        self.uptimeZero = uptimeZero
        test = BuzzTest(haptic: haptic, seed: UInt64.random(in: 1...UInt64.max), pose: pose, poseFrom: poseFrom)
    }

    /// The bench check: every kind `checksPerKind` times, shuffled, a bit over a second apart. `done` once it is over.
    init(checkFrom uptimeZero: Double, done: @escaping () -> Void) {
        haptic = Self.haptics[0].type
        self.uptimeZero = uptimeZero
        check = BuzzLog(mode: "check", haptic: Self.haptics[0].name)
        let order = Self.haptics.flatMap { Array(repeating: $0.name, count: Self.checksPerKind) }.shuffled()
        playNext(order[...], done)
    }

    private static func type(_ name: String) -> WKHapticType {
        haptics.first { $0.name == name }?.type ?? haptics[0].type
    }

    // MARK: - The test

    /// Called on the motion queue for every sample: seconds_elapsed and the total acceleration in g.
    func sample(_ t: Double, _ s: BuzzVec) {
        lock.lock()
        let order = test?.sample(t: t, now: elapsed(), s)
        lock.unlock()
        guard let order else { return }
        DispatchQueue.main.asyncAfter(deadline: .now() + max(0, order.at - elapsed()), qos: .userInteractive,
                                      flags: .enforceQoS) { [weak self] in
            guard let self, !self.stopped else { return }
            let p = self.play(self.haptic)
            self.lock.lock()
            self.test?.played(order.index, called: p.called, returned: p.returned, appState: p.state)
            self.lock.unlock()
        }
    }

    /// One line for the screen.
    var status: String {
        lock.lock()
        defer { lock.unlock() }
        if let check { return "Buzz check: \(check.checks.count) of \(Self.haptics.count * Self.checksPerKind)" }
        guard let test else { return "" }
        if test.learnedPose == nil {
            return "Learning your swing: \(min(test.log.learnHits, SwingWatcher.learnK)) of \(SwingWatcher.learnK)"
        }
        return "Buzz test: \(test.log.trials.filter { $0.contactS != nil }.count) swings"
    }

    /// The racket-back position, once known.
    var pose: BuzzVec? {
        lock.lock()
        defer { lock.unlock() }
        return test?.learnedPose
    }

    /// No buzz after this. Main thread.
    func stop() { stopped = true }

    /// The finished log: ask once the last sample is in.
    var log: BuzzLog? {
        lock.lock()
        defer { lock.unlock() }
        return check ?? test?.log
    }

    // MARK: - Playing

    private func elapsed() -> Double { ProcessInfo.processInfo.systemUptime - uptimeZero }

    private func play(_ type: WKHapticType) -> (called: Double, returned: Double, state: String) {
        let state: String
        switch WKApplication.shared().applicationState {
        case .active: state = "active"
        case .inactive: state = "inactive"
        case .background: state = "background"
        @unknown default: state = "unknown"
        }
        let called = elapsed()
        WKInterfaceDevice.current().play(type)
        return (called, elapsed(), state)
    }

    private func playNext(_ order: ArraySlice<String>, _ done: @escaping () -> Void) {
        // The first waits for the recording's own start buzz to die away.
        let wait = order.count == Self.haptics.count * Self.checksPerKind ? 3.0 : Double.random(in: 1.0...1.4)
        DispatchQueue.main.asyncAfter(deadline: .now() + wait) { [weak self] in
            guard let self, !self.stopped else { return }
            guard let name = order.first else {
                done()
                return
            }
            let p = self.play(Self.type(name))
            self.lock.lock()
            self.check?.checks.append(BuzzPlay(haptic: name, calledS: p.called, returnedS: p.returned, appState: p.state))
            self.lock.unlock()
            self.playNext(order.dropFirst(), done)
        }
    }
}
