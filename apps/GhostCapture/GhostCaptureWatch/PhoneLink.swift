import Foundation
import WatchConnectivity

/// The watch's side of WatchConnectivity: commands from GhostCapture on the phone, the clock
/// pings, live status and the file transfer. Every callback arrives on the main thread.
final class PhoneLink: NSObject, WCSessionDelegate {
    var onCommand: ((_ message: [String: Any], _ reply: (([String: Any]) -> Void)?) -> Void)?
    var onReachability: ((Bool) -> Void)?
    var onTransferFinished: ((_ recordingId: String, _ name: String, _ error: Error?) -> Void)?

    private let pingQueue = DispatchQueue(label: "ghostwatch.ping")

    private var session: WCSession? { WCSession.isSupported() ? WCSession.default : nil }

    func activate() {
        guard let s = session else { return }
        s.delegate = self
        s.activate()
    }

    var isReachable: Bool { session?.isReachable ?? false }

    /// Up to `count` pings, one after another. Each keeps four times: watch send (t1, uptime),
    /// phone receive and reply (t2, t3, the phone's capture clock) and watch receive (t4).
    /// `done` gets the pings that came back, on the main thread, within about 6 seconds.
    func pingBurst(label: String, count: Int, done: @escaping ([ClockExchange]) -> Void) {
        let q = pingQueue
        q.async { [self] in
            var results: [ClockExchange] = []
            var finished = false
            let deadline = ProcessInfo.processInfo.systemUptime + 5.0
            func finish() {
                guard !finished else { return }
                finished = true
                let out = results
                DispatchQueue.main.async { done(out) }
            }
            func next(_ left: Int) {
                guard !finished else { return }
                guard left > 0, let s = session, s.activationState == .activated, s.isReachable,
                      ProcessInfo.processInfo.systemUptime < deadline else {
                    finish()
                    return
                }
                let t1 = ProcessInfo.processInfo.systemUptime
                s.sendMessage(["op": "ping", "t1": t1], replyHandler: { reply in
                    let t4 = ProcessInfo.processInfo.systemUptime
                    q.async {
                        if let t2 = reply["t2"] as? Double, let t3 = reply["t3"] as? Double {
                            results.append(ClockExchange(burst: label, watchSendS: t1, phoneReceiveS: t2,
                                                         phoneReplyS: t3, watchReceiveS: t4))
                        }
                        q.asyncAfter(deadline: .now() + 0.03) { next(left - 1) }
                    }
                }, errorHandler: { _ in
                    q.asyncAfter(deadline: .now() + 0.1) { next(left - 1) }
                })
            }
            q.asyncAfter(deadline: .now() + 6.0) { finish() }
            next(count)
        }
    }

    /// Fire and forget, only while the phone is reachable (live status for its screen).
    func send(_ message: [String: Any]) {
        guard let s = session, s.activationState == .activated, s.isReachable else { return }
        s.sendMessage(message, replyHandler: nil, errorHandler: nil)
    }

    /// One burst's pings, for the phone's own copy beside the clip: sent now when the phone is
    /// reachable, otherwise queued (WatchConnectivity delivers it when it can). The phone
    /// replaces a burst it gets twice, so a send that fails and is queued again is harmless.
    func sendClock(_ payload: [String: Any]) {
        guard let s = session, s.activationState == .activated else { return }
        if s.isReachable {
            s.sendMessage(payload, replyHandler: nil, errorHandler: { _ in s.transferUserInfo(payload) })
        } else {
            s.transferUserInfo(payload)
        }
    }

    /// Queues a file for the phone. WatchConnectivity keeps trying while the app runs.
    func transfer(file: URL, recordingId: String, name: String) -> Bool {
        guard let s = session, s.activationState == .activated else { return false }
        s.transferFile(file, metadata: ["recording_id": recordingId, "name": name])
        return true
    }

    // MARK: - WCSessionDelegate (called on a background queue)

    func session(_ session: WCSession, activationDidCompleteWith activationState: WCSessionActivationState,
                 error: Error?) {
        let reachable = session.isReachable
        DispatchQueue.main.async { self.onReachability?(reachable) }
    }

    func sessionReachabilityDidChange(_ session: WCSession) {
        let reachable = session.isReachable
        DispatchQueue.main.async { self.onReachability?(reachable) }
    }

    func session(_ session: WCSession, didReceiveMessage message: [String: Any],
                 replyHandler: @escaping ([String: Any]) -> Void) {
        DispatchQueue.main.async { self.onCommand?(message, replyHandler) }
    }

    func session(_ session: WCSession, didReceiveMessage message: [String: Any]) {
        DispatchQueue.main.async { self.onCommand?(message, nil) }
    }

    /// The phone queues a stop this way when the watch was out of reach.
    func session(_ session: WCSession, didReceiveUserInfo userInfo: [String: Any] = [:]) {
        DispatchQueue.main.async { self.onCommand?(userInfo, nil) }
    }

    func session(_ session: WCSession, didFinish fileTransfer: WCSessionFileTransfer, error: Error?) {
        let id = fileTransfer.file.metadata?["recording_id"] as? String ?? ""
        let name = fileTransfer.file.metadata?["name"] as? String ?? ""
        DispatchQueue.main.async { self.onTransferFinished?(id, name, error) }
    }
}
