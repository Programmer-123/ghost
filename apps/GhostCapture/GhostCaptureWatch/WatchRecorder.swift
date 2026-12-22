import Foundation
import WatchKit

/// Runs the watch app: arming (staying awake with the wrist down), recording a block when the
/// phone's record button says so (or from the watch's own button), the clock pings, writing
/// watch.json, and sending the block's two files to the phone. Main thread only.
///
/// One folder per block, Documents/recordings/<recording id>/:
///   WristMotion.csv  the motion, in Sensor Logger's watch layout (MotionRecorder)
///   watch.json       the sidecar (WatchSidecar), with the clock pings
///   .sent            written once the phone has both files
final class WatchRecorder: ObservableObject {
    enum Phase: String { case idle, arming, armed, recording, saving }

    @Published private(set) var phase: Phase = .idle
    @Published private(set) var keeperName = "none"
    @Published private(set) var block = ""
    @Published private(set) var samples = 0
    @Published private(set) var rateHz = 0.0
    @Published private(set) var elapsed = 0.0
    @Published private(set) var phoneReachable = false
    @Published private(set) var message = "Tap Arm, then record from GhostCapture on the phone."
    @Published private(set) var unsentCount = 0
    /// The buzz test (BuzzRunner). Off every time the app starts, and off means recordings are exactly as before.
    @Published var buzzOn = false {
        didSet { if !buzzOn { buzzPose = nil } }  // off and on again = learn the racket-back position afresh
    }
    @Published private(set) var buzzHaptic = BuzzRunner.haptics[0].name
    @Published private(set) var buzzStatus = ""

    static let defaultMaxSeconds = 300.0  // the phone's 4 minute block, plus a margin
    static let pingsPerBurst = 12
    static let keptSentRecordings = 40

    static let recordingsFolder: URL = {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return docs.appendingPathComponent("recordings", isDirectory: true)
    }()

    private struct Current {
        var id: String
        var block: String
        var startedBy: String
        var folder: URL
        var startUptime: Double
        var uptimeToUnix: Double
        var startedAt: Date
        var maxSeconds: Double
        var keeper: String
        var buzz: BuzzRunner?
    }

    private let motion = MotionRecorder()
    private let link = PhoneLink()
    private var keeper: BackgroundKeeper?
    private var current: Current?
    private var timer: Timer?
    private var buzzPose: (pose: BuzzVec, from: String)?  // learned in an earlier block, kept while buzzOn stays on
    private var exchanges: [String: [ClockExchange]] = [:]  // recording id -> pings so far
    private var inFlight: [String: Set<String>] = [:]  // recording id -> files still being sent

    init() {
        link.onCommand = { [weak self] message, reply in self?.handle(message, reply: reply) }
        link.onReachability = { [weak self] reachable in self?.phoneReachable = reachable }
        link.onTransferFinished = { [weak self] id, name, error in self?.transferFinished(id, name, error) }
        link.activate()
        try? FileManager.default.createDirectory(at: Self.recordingsFolder, withIntermediateDirectories: true)
        refreshUnsent()
    }

    // MARK: - Arming

    func arm() {
        guard phase == .idle else { return }
        phase = .arming
        message = "Starting…"
        startKeeper(WorkoutKeeper()) { [weak self] ok in
            guard let self, !ok else { return }
            // No HealthKit in this build, or permission refused: the one-hour session instead.
            self.startKeeper(ExtendedRuntimeKeeper()) { ok in
                guard !ok else { return }
                self.keeperName = "none"
                self.message = "Could not keep running with the wrist down. Keep the app on screen, or use Sensor Logger."
                if self.phase == .arming { self.phase = .armed }
            }
        }
    }

    func disarm() {
        if phase == .recording { stop(by: "watch: disarmed") }
        keeper?.stop()
        keeper = nil
        keeperName = "none"
        if phase == .armed || phase == .arming { phase = .idle }
        message = "Disarmed."
    }

    private func startKeeper(_ k: BackgroundKeeper, _ done: @escaping (Bool) -> Void) {
        k.onEnded = { [weak self, weak k] why in
            guard let self, let k, self.keeper === k else { return }
            self.keeper = nil
            self.keeperName = "none"
            self.message = "Stopped running in the background: \(why). Tap Arm again."
            if self.phase == .armed { self.phase = .idle }
        }
        k.start { [weak self] error in
            guard let self else { return }
            if let error {
                self.message = "\(k.name): \(error.localizedDescription)"
                done(false)
                return
            }
            self.keeper = k
            self.keeperName = k.name
            if self.phase == .arming { self.phase = .armed }
            self.message = "Armed. The phone's record button starts and stops the watch."
            done(true)
        }
    }

    // MARK: - Recording

    /// The watch's own button: a recording the phone did not start, paired by time later.
    func startHere() {
        let id = "GCW_\(Self.fileStamp(Date()))_watch"
        start(id: id, block: buzzOn ? "buzz" : "watch", by: "watch", maxSeconds: Self.defaultMaxSeconds)
    }

    /// The bench check: a still arm on a table, every kind of buzz a few times. It stops by itself after half a minute.
    func startBuzzCheck() {
        guard phase == .idle || phase == .armed else { return }
        start(id: "GCW_\(Self.fileStamp(Date()))_buzzcheck_watch", block: "buzz-check", by: "watch", maxSeconds: 90,
              buzzCheck: true)
    }

    func nextBuzzHaptic() {
        let names = BuzzRunner.haptics.map(\.name)
        buzzHaptic = names[((names.firstIndex(of: buzzHaptic) ?? 0) + 1) % names.count]
    }

    /// The runner for this block, or nil (with the reason) when it must not buzz.
    private func buzzRunner(block: String, uptimeZero: Double) -> (runner: BuzzRunner?, why: String?) {
        guard buzzOn else { return (nil, nil) }
        if block.range(of: "^T[0-9]{2}$", options: .regularExpression) != nil {
            return (nil, "No buzzes: \(block) is a trial.")
        }
        if block.trimmingCharacters(in: .whitespaces).lowercased().hasPrefix("normal") {
            return (nil, "No buzzes: \(block) is your baseline.")  // services/coach/baseline.py goes by the name
        }
        // watchOS drops haptics with the wrist down unless a workout runs.
        guard keeper is WorkoutKeeper else { return (nil, "No buzzes: tap Arm first and allow Health.") }
        return (BuzzRunner(haptic: buzzHaptic, pose: buzzPose?.pose, poseFrom: buzzPose?.from, uptimeZero: uptimeZero), nil)
    }

    @discardableResult
    func start(id: String, block: String, by: String, maxSeconds: Double, buzzCheck: Bool = false) -> Bool {
        if phase == .recording {
            if current?.id == id { return true }  // the same start twice
            stop(by: "a new recording started")
        }
        let folder = Self.recordingsFolder.appendingPathComponent(id, isDirectory: true)
        let uptime = ProcessInfo.processInfo.systemUptime
        let toUnix = Date().timeIntervalSince1970 - ProcessInfo.processInfo.systemUptime
        var (buzz, whyNoBuzz) = buzzCheck ? (nil, nil) : buzzRunner(block: block, uptimeZero: uptime)
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try motion.start(file: folder.appendingPathComponent(MotionRecorder.fileName), uptimeZero: uptime,
                             uptimeToUnix: toUnix, onSample: buzz.map { b in { b.sample($0, $1) } })
        } catch {
            message = "Could not start: \(error.localizedDescription)"
            return false
        }
        if buzzCheck {
            buzz = BuzzRunner(checkFrom: uptime) { [weak self] in
                guard let self, self.current?.id == id else { return }
                self.stop(by: "buzz check done")
            }
        }
        current = Current(id: id, block: block, startedBy: by, folder: folder, startUptime: uptime,
                          uptimeToUnix: toUnix, startedAt: Date(), maxSeconds: max(10, maxSeconds),
                          keeper: keeper?.name ?? "none (only while on screen)", buzz: buzz)
        self.block = block.isEmpty ? id : block
        phase = .recording
        samples = 0
        rateHz = 0
        elapsed = 0
        buzzStatus = buzz?.status ?? ""
        message = whyNoBuzz ?? (by == "phone" ? "Recording, started by the phone." : "Recording, started on the watch.")
        startTimer()
        WKInterfaceDevice.current().play(.start)
        link.pingBurst(label: "start", count: Self.pingsPerBurst) { [weak self] pings in
            guard let self, !pings.isEmpty else { return }
            self.exchanges[id, default: []] += pings
            self.link.sendClock(Self.clockPayload(id: id, block: block, burst: "start", uptimeZero: uptime,
                                                  uptimeToUnix: toUnix, pings: pings))
        }
        return true
    }

    func stop(by reason: String) {
        guard phase == .recording, let cur = current else { return }
        current = nil
        cur.buzz?.stop()
        timer?.invalidate()
        timer = nil
        phase = .saving
        message = "Saving…"
        WKInterfaceDevice.current().play(.stop)
        let group = DispatchGroup()
        var summary: MotionRecorder.Summary?
        group.enter()
        motion.stop { s in
            DispatchQueue.main.async {
                summary = s
                group.leave()
            }
        }
        group.enter()
        link.pingBurst(label: "end", count: Self.pingsPerBurst) { [weak self] pings in
            if let self, !pings.isEmpty {
                self.exchanges[cur.id, default: []] += pings
                self.link.sendClock(Self.clockPayload(id: cur.id, block: cur.block, burst: "end",
                                                      uptimeZero: cur.startUptime, uptimeToUnix: cur.uptimeToUnix,
                                                      pings: pings))
            }
            group.leave()
        }
        group.notify(queue: .main) { [weak self] in
            guard let self, let summary else { return }
            self.finish(cur, summary: summary, stoppedBy: reason)
        }
    }

    private func finish(_ cur: Current, summary: MotionRecorder.Summary, stoppedBy: String) {
        let pings = (exchanges.removeValue(forKey: cur.id) ?? []).sorted { $0.watchSendS < $1.watchSendS }
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        var sidecar = WatchSidecar(
            appVersion: (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "?",
            recordingId: cur.id,
            block: cur.block,
            startedBy: cur.startedBy,
            stoppedBy: stoppedBy,
            startedUtc: iso.string(from: cur.startedAt),
            deviceModel: WatchSidecarWriter.deviceModel(),
            watchosVersion: WatchSidecarWriter.watchosVersion(),
            sessionType: cur.keeper,
            motion: MotionInfo(file: MotionRecorder.fileName, referenceFrame: "xArbitraryZVertical",
                               requestedRateHz: MotionRecorder.requestedRateHz,
                               achievedRateHz: summary.achievedRateHz, sampleCount: summary.sampleCount,
                               durationS: summary.durationS, gapCount: summary.gapCount,
                               longestGapS: summary.longestGapS, gaps: summary.gaps,
                               units: "acceleration and gravity in g, rotation rate in rad/s, quaternion w x y z; time in Unix ns on the watch's clock"),
            clock: WatchClockInfo(
                watchClock: "watch uptime (ProcessInfo.systemUptime, the base of CMLogItem.timestamp)",
                phoneClock: "GhostCapture's capture clock on the phone (the clip sidecar's clock.first_video_pts_s)",
                uptimeAtZeroS: cur.startUptime, uptimeToUnixS: cur.uptimeToUnix, exchanges: pings,
                note: "WatchConnectivity pings over Bluetooth: good to tens of ms, a first guess and a cross-check only. The claps stay the fine sync.")
        )
        sidecar.buzz = cur.buzz?.log
        if buzzOn, let pose = cur.buzz?.pose, buzzPose == nil { buzzPose = (pose, cur.id) }
        var problem = summary.error.map { "Motion: \($0). " } ?? ""
        do {
            try WatchSidecarWriter.write(sidecar, to: cur.folder.appendingPathComponent("watch.json"))
        } catch {
            problem += "watch.json did not save: \(error.localizedDescription). "
        }
        samples = summary.sampleCount
        rateHz = summary.achievedRateHz ?? 0
        let sending = send(cur.id)
        message = problem + String(format: "%@: %d samples at %.1f Hz, %d gaps, %d pings. %@", cur.block,
                                   summary.sampleCount, rateHz, summary.gapCount, pings.count,
                                   sending ? "Sending to the phone…" : "Not sent yet: tap Send again.")
        if phase == .saving { phase = keeper == nil ? .idle : .armed }
        pruneSent()
        refreshUnsent()
    }

    // MARK: - Commands from the phone

    private func handle(_ message: [String: Any], reply: (([String: Any]) -> Void)?) {
        switch message["op"] as? String {
        case "start":
            let id = Self.safeName(message["recording_id"] as? String) ?? "GCW_\(Self.fileStamp(Date()))_phone"
            let block = (message["block"] as? String) ?? ""
            let maxS = (message["max_s"] as? Double) ?? Self.defaultMaxSeconds
            let ok = start(id: id, block: block, by: "phone", maxSeconds: maxS)
            var payload = statusPayload()
            if !ok { payload["error"] = self.message }
            reply?(payload)
        case "stop":
            let id = message["recording_id"] as? String
            if phase == .recording, id == nil || id == current?.id {
                let reason = (message["reason"] as? String).map { "phone: \($0)" } ?? "phone"
                stop(by: reason)
            }
            reply?(statusPayload())
        case "status":
            reply?(statusPayload())
        default:
            reply?(["error": "unknown op"])
        }
    }

    private func statusPayload() -> [String: Any] {
        var p: [String: Any] = ["op": "status", "phase": phase.rawValue, "keeper": keeperName,
                                "samples": samples, "rate_hz": rateHz, "unsent": unsentCount]
        if let id = current?.id { p["recording_id"] = id }
        return p
    }

    private func startTimer() {
        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in self?.tick() }
    }

    private func tick() {
        guard phase == .recording, let cur = current else { return }
        elapsed = ProcessInfo.processInfo.systemUptime - cur.startUptime
        let live = motion.live
        samples = live.samples
        rateHz = live.rateHz
        if let buzz = cur.buzz { buzzStatus = buzz.status }
        link.send(statusPayload())
        if elapsed >= cur.maxSeconds { stop(by: "time limit") }
    }

    // MARK: - Sending to the phone

    private func send(_ id: String) -> Bool {
        let folder = Self.recordingsFolder.appendingPathComponent(id, isDirectory: true)
        var queued = Set<String>()
        for name in [MotionRecorder.fileName, "watch.json"] {
            let url = folder.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            if link.transfer(file: url, recordingId: id, name: name) { queued.insert(name) }
        }
        inFlight[id] = queued.isEmpty ? nil : queued
        return !queued.isEmpty
    }

    func resendUnsent() {
        for id in unsentIds() { _ = send(id) }
        message = "Sending again…"
        refreshUnsent()
    }

    private func transferFinished(_ id: String, _ name: String, _ error: Error?) {
        guard var left = inFlight[id] else { return }
        if let error {
            inFlight[id] = nil
            message = "Sending \(id) failed: \(error.localizedDescription). Tap Send again."
            refreshUnsent()
            return
        }
        left.remove(name)
        if left.isEmpty {
            inFlight[id] = nil
            let marker = Self.recordingsFolder.appendingPathComponent(id).appendingPathComponent(".sent")
            FileManager.default.createFile(atPath: marker.path, contents: Data())
            message = "\(id) is on the phone."
        } else {
            inFlight[id] = left
        }
        refreshUnsent()
    }

    /// Finished recordings the phone does not have yet, and that are not being sent right now.
    private func unsentIds() -> [String] {
        let fm = FileManager.default
        let items = (try? fm.contentsOfDirectory(at: Self.recordingsFolder, includingPropertiesForKeys: nil)) ?? []
        return items.compactMap { url -> String? in
            let id = url.lastPathComponent
            guard id != current?.id, inFlight[id] == nil,
                  fm.fileExists(atPath: url.appendingPathComponent("watch.json").path),
                  !fm.fileExists(atPath: url.appendingPathComponent(".sent").path) else { return nil }
            return id
        }.sorted()
    }

    private func refreshUnsent() { unsentCount = unsentIds().count }

    /// Keeps the newest sent recordings; never deletes one the phone does not have.
    private func pruneSent() {
        let fm = FileManager.default
        let items = (try? fm.contentsOfDirectory(at: Self.recordingsFolder, includingPropertiesForKeys: nil)) ?? []
        let sent = items.filter { fm.fileExists(atPath: $0.appendingPathComponent(".sent").path) }
            .sorted { $0.lastPathComponent > $1.lastPathComponent }
        for url in sent.dropFirst(Self.keptSentRecordings) { try? fm.removeItem(at: url) }
    }

    // MARK: - Helpers

    /// One burst of pings for the phone, which keeps its own copy beside the clip
    /// (<clip base>.watchclock.json): the clip's folder then has them even if this
    /// recording's files never reach the phone.
    static func clockPayload(id: String, block: String, burst: String, uptimeZero: Double, uptimeToUnix: Double,
                             pings: [ClockExchange]) -> [String: Any] {
        ["op": "clock", "recording_id": id, "block": block, "burst": burst, "uptime_at_zero_s": uptimeZero,
         "uptime_to_unix_s": uptimeToUnix,
         "exchanges": pings.map { [$0.watchSendS, $0.phoneReceiveS, $0.phoneReplyS, $0.watchReceiveS] }]
    }

    /// A recording id from the phone, used as a folder name: letters, digits, "_", "-" and "." only.
    static func safeName(_ name: String?) -> String? {
        guard let name, name.range(of: "^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$", options: .regularExpression) != nil
        else { return nil }
        return name
    }

    static func fileStamp(_ date: Date) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = TimeZone(identifier: "UTC")
        f.dateFormat = "yyyyMMdd'T'HHmmss'Z'"
        return f.string(from: date)
    }
}
