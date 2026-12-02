import Combine
import CoreMedia
import SwiftUI
import WatchConnectivity

@main
struct GhostCaptureApp: App {
    @StateObject private var camera = CameraController()
    @StateObject private var watch = WatchLink()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(camera)
                .environmentObject(watch)
                .preferredColorScheme(.dark)
                .persistentSystemOverlays(.hidden)
        }
        .onChange(of: scenePhase) { _, phase in
            // The camera stops when the app leaves the screen, so close the clip properly first.
            if phase != .active, camera.isRecording {
                camera.stopRecording(reason: "app left the screen")
            }
            UIApplication.shared.isIdleTimerDisabled = (phase == .active)
        }
    }
}

// WatchLink is kept in this file, not a file of its own, so a project generated before the watch
// app existed still builds without running xcodegen generate again.

/// The phone's side of the GhostCapture watch app (apps/GhostCapture/GhostCaptureWatch).
///
/// Off unless the Watch switch is on. Then nothing here runs, and recording works exactly as
/// it did before the watch app existed: Sensor Logger stays the fallback. With it on:
/// - the record button starts and stops the watch too. The recording id is the clip's base
///   name, so the watch's folder pairs with the clip, and the clip's sidecar says so ("watch");
/// - the watch pings this phone at the start and the end of each recording. The replies carry
///   this phone's capture clock, the clock of the clip sidecar's first_video_pts_s. The watch
///   sends each burst back, and it is saved at once as <clip base>.watchclock.json beside the
///   clip, with the chosen offset and its bound;
/// - the watch's two files land in Documents as <clip base>_watch/, next to the clip, and a
///   zip of that folder goes in Caches for the Share button.
final class WatchLink: NSObject, ObservableObject {
    enum Level { case off, warning, ready, recording }

    @Published var enabled: Bool {
        didSet {
            UserDefaults.standard.set(enabled, forKey: Self.enabledKey)
            if enabled { activate() }
            problem = nil
            refresh()
        }
    }
    @Published private(set) var status = "Watch: off (Sensor Logger)"
    @Published private(set) var level: Level = .off
    @Published private(set) var lastReceived: String?

    static let enabledKey = "watchEnabled"
    static let files: Set<String> = ["WristMotion.csv", "watch.json"]

    private var session: WCSession?
    private weak var camera: CameraController?
    private var watchStatus: [String: Any] = [:]  // main thread: the watch's last status
    private var problem: String?  // main thread: the last failure, until the next start

    override init() {
        enabled = UserDefaults.standard.bool(forKey: Self.enabledKey)
        super.init()
        if enabled { activate() }
        refresh()
    }

    /// Hooks the record button and the capture clock. Call once, on the main thread.
    func attach(to camera: CameraController) {
        self.camera = camera
        camera.onRecordingStart = { [weak self] base, block in self?.recordingStarted(id: base, block: block) }
        camera.onRecordingStop = { [weak self] base, reason in self?.recordingStopped(id: base, reason: reason) }
    }

    private func activate() {
        guard session == nil, WCSession.isSupported() else { return }
        let s = WCSession.default
        s.delegate = self
        s.activate()
        session = s
    }

    /// Now, on the clock of the clip's frame and sound time stamps.
    private func now() -> Double {
        CMTimeGetSeconds(CMClockGetTime(camera?.captureClock ?? CMClockGetHostTimeClock()))
    }

    // MARK: - The record button

    /// Returns what the clip's sidecar says about the watch, or nil when the switch is off.
    private func recordingStarted(id: String, block: String) -> SidecarWatch? {
        guard enabled else { return nil }
        watchStatus = [:]
        problem = nil
        var note = SidecarWatch(recordingId: id, startSent: false, note: "", clockFile: Self.clockFileURL(id).lastPathComponent,
                                motionFolder: "\(id)_watch")
        guard let s = session, s.activationState == .activated, s.isPaired, s.isWatchAppInstalled else {
            refresh()
            note.note = "not started: \(status)"
            return note
        }
        guard s.isReachable else {
            problem = "not reachable, so this clip has no watch file (open Ghost on the watch, tap Arm)"
            refresh()
            note.note = "not started: the watch was not reachable"
            return note
        }
        let message: [String: Any] = ["op": "start", "recording_id": id, "block": block,
                                      "max_s": CameraController.maxBlockSeconds + 30]
        s.sendMessage(message, replyHandler: { [weak self] reply in
            DispatchQueue.main.async {
                if let error = reply["error"] as? String { self?.problem = "did not start: \(error)" }
                self?.watchStatus = reply
                self?.refresh()
            }
        }, errorHandler: { [weak self] error in
            DispatchQueue.main.async {
                self?.problem = "did not start: \(error.localizedDescription)"
                self?.refresh()
            }
        })
        note.startSent = true
        note.note = "start sent to the watch; the clock pings go in clock_file as they arrive, and the watch's files in motion_folder after the clip stops"
        return note
    }

    private func recordingStopped(id: String, reason: String) {
        guard enabled, let s = session, s.activationState == .activated else { return }
        let message: [String: Any] = ["op": "stop", "recording_id": id, "reason": reason]
        if s.isReachable {
            s.sendMessage(message, replyHandler: { [weak self] reply in
                DispatchQueue.main.async {
                    self?.watchStatus = reply
                    self?.refresh()
                }
            }, errorHandler: { _ in
                s.transferUserInfo(message)  // delivered when the watch app next runs
            })
        } else {
            s.transferUserInfo(message)
        }
    }

    // MARK: - Status line

    private func refresh() {
        let (text, lvl) = describe()
        if status != text { status = text }
        if level != lvl { level = lvl }
    }

    private func describe() -> (String, Level) {
        guard enabled else { return ("Watch: off (Sensor Logger)", .off) }
        guard WCSession.isSupported() else { return ("Watch: this phone cannot pair a watch", .warning) }
        guard let s = session, s.activationState == .activated else { return ("Watch: connecting…", .warning) }
        guard s.isPaired else { return ("Watch: no paired watch", .warning) }
        guard s.isWatchAppInstalled else { return ("Watch: Ghost is not installed on the watch", .warning) }
        if let problem { return ("Watch: \(problem)", .warning) }
        guard s.isReachable else { return ("Watch: not reachable (open Ghost on the watch, tap Arm)", .warning) }
        if (watchStatus["phase"] as? String) == "recording" {
            let n = watchStatus["samples"] as? Int ?? 0
            let hz = watchStatus["rate_hz"] as? Double ?? 0
            return (String(format: "Watch: recording, %d samples at %.0f Hz", n, hz), .recording)
        }
        if let last = lastReceived { return ("Watch: ready. Received \(last)", .ready) }
        return ("Watch: ready", .ready)
    }

    // MARK: - Messages from the watch (main thread)

    private func handle(_ message: [String: Any]) {
        switch message["op"] as? String {
        case "status":
            watchStatus = message
            if (message["phase"] as? String) == "recording" { problem = nil }
            refresh()
        case "clock":
            receivedClock(message)
        default:
            break
        }
    }

    /// <clip base>.watchclock.json, beside the clip and its sidecar.
    static func clockFileURL(_ id: String) -> URL {
        CameraController.documents.appendingPathComponent("\(id).watchclock.json")
    }

    /// One burst of clock pings: saved at once, so the clip's folder has them even if the
    /// watch's files never arrive. The same burst twice (sent, then queued) replaces itself.
    private func receivedClock(_ m: [String: Any]) {
        guard let id = m["recording_id"] as? String, Self.isSafe(id), let burst = m["burst"] as? String,
              Self.isSafe(burst), let rows = m["exchanges"] as? [[Double]] else { return }
        let url = Self.clockFileURL(id)
        var file = WatchClockFile.read(url)
            ?? WatchClockFile(recordingId: id, block: m["block"] as? String ?? "", clock: WatchClockPings())
        file.merge(burst: burst, rows: rows, uptimeAtZeroS: m["uptime_at_zero_s"] as? Double,
                   uptimeToUnixS: m["uptime_to_unix_s"] as? Double)
        do {
            try WatchClockFile.write(file, to: url)
        } catch {
            problem = "could not save the clock pings: \(error.localizedDescription)"
        }
        refresh()
    }

    // MARK: - Files from the watch

    /// Runs on the session's queue. The file is deleted when this returns, so it is moved now.
    private func received(_ file: WCSessionFile) {
        guard let id = file.metadata?["recording_id"] as? String, let name = file.metadata?["name"] as? String,
              Self.isSafe(id), Self.files.contains(name) else { return }
        let fm = FileManager.default
        let folder = CameraController.documents.appendingPathComponent("\(id)_watch", isDirectory: true)
        do {
            try fm.createDirectory(at: folder, withIntermediateDirectories: true)
            let dest = folder.appendingPathComponent(name)
            if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
            try fm.moveItem(at: file.fileURL, to: dest)
        } catch {
            DispatchQueue.main.async {
                self.problem = "could not save \(name): \(error.localizedDescription)"
                self.refresh()
            }
            return
        }
        let complete = Self.files.allSatisfy { fm.fileExists(atPath: folder.appendingPathComponent($0).path) }
        if complete { Self.zipForSharing(folder, id: id) }
        DispatchQueue.main.async {
            if complete { self.lastReceived = id }
            self.refresh()
        }
    }

    /// A recording id from the watch, used as a file name: letters, digits, "_", "-" and "." only.
    static func isSafe(_ name: String) -> Bool {
        name.range(of: "^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$", options: .regularExpression) != nil
    }

    static var shareFolder: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("watch-share", isDirectory: true)
    }

    @discardableResult
    static func zipForSharing(_ folder: URL, id: String) -> URL? {
        let fm = FileManager.default
        let dest = shareFolder.appendingPathComponent("\(id)_watch.zip")
        try? fm.createDirectory(at: shareFolder, withIntermediateDirectories: true)
        var made: URL?
        var error: NSError?
        // Reading a folder "for uploading" hands back a zip of it.
        NSFileCoordinator().coordinate(readingItemAt: folder, options: .forUploading, error: &error) { zip in
            try? fm.removeItem(at: dest)
            if (try? fm.copyItem(at: zip, to: dest)) != nil { made = dest }
        }
        return made
    }

    /// For the Share button: the clip's clock pings, and its watch files as one zip once both arrived.
    func shareItems(forClip clip: URL) -> [URL] {
        let id = clip.deletingPathExtension().lastPathComponent
        let fm = FileManager.default
        let zip = Self.shareFolder.appendingPathComponent("\(id)_watch.zip")
        return [Self.clockFileURL(id), zip].filter { fm.fileExists(atPath: $0.path) }
    }
}

extension WatchLink: WCSessionDelegate {
    func session(_ session: WCSession, activationDidCompleteWith activationState: WCSessionActivationState,
                 error: Error?) {
        DispatchQueue.main.async { self.refresh() }
    }

    func sessionDidBecomeInactive(_ session: WCSession) {}

    func sessionDidDeactivate(_ session: WCSession) {
        session.activate()  // the phone switched to another watch
    }

    func sessionWatchStateDidChange(_ session: WCSession) {
        DispatchQueue.main.async { self.refresh() }
    }

    func sessionReachabilityDidChange(_ session: WCSession) {
        DispatchQueue.main.async { self.refresh() }
    }

    func session(_ session: WCSession, didReceiveMessage message: [String: Any],
                 replyHandler: @escaping ([String: Any]) -> Void) {
        let t2 = now()  // first, before anything else: the ping's receive time
        if message["op"] as? String == "ping" {
            replyHandler(["t2": t2, "t3": now()])
            return
        }
        replyHandler([:])
        DispatchQueue.main.async { self.handle(message) }
    }

    func session(_ session: WCSession, didReceiveMessage message: [String: Any]) {
        DispatchQueue.main.async { self.handle(message) }
    }

    /// Clock pings the watch queued while this phone was out of reach.
    func session(_ session: WCSession, didReceiveUserInfo userInfo: [String: Any] = [:]) {
        DispatchQueue.main.async { self.handle(userInfo) }
    }

    func session(_ session: WCSession, didReceive file: WCSessionFile) {
        received(file)
    }
}
