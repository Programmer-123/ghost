import Foundation

// The phone's calls to the Mac for "Send to Mac after Stop" (the phone as the remote):
//
//   PUT  /capture/<clip>.json            the sidecar, first
//   PUT  /capture/<clip>.mov?played=N    the clip, with the hits the player says were played (left off with no count)
//   POST /remote/coach                   {"session", "hit_ids"}: the coach's cue for that clip's hits
//
// All three carry the shared token in the X-Ghost-Token header. The manual Upload button still goes through
// Uploader.swift, unchanged.

/// Something the player should read, in plain words.
struct RemoteError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

/// What the Mac said about a clip: 201 complete, or 422 measured but not complete. Both carry the rows.
struct ClipOutcome {
    let status: Int
    let reply: CaptureReply
}

/// Who the coach is asked about.
enum CoachAsk {
    case hits(session: String, ids: [String])
    case rehearsal  // the Mac's MOCK hits, for testing the chain at home
}

/// The body of POST /remote/coach.
private struct CoachBody: Encodable {
    var session: String?
    var hitIds: [String]?
    var rehearsal: Bool
    var voice: Bool

    enum CodingKeys: String, CodingKey {
        case session, rehearsal, voice
        case hitIds = "hit_ids"
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(session, forKey: .session)
        try c.encodeIfPresent(hitIds, forKey: .hitIds)
        try c.encode(rehearsal, forKey: .rehearsal)
        try c.encode(voice, forKey: .voice)
    }
}

/// Tells the screen how much of the clip has left the phone. Called on the session's own queue.
private final class UploadWatcher: NSObject, URLSessionTaskDelegate {
    private let report: @Sendable (Int64, Int64) -> Void

    init(report: @escaping @Sendable (Int64, Int64) -> Void) {
        self.report = report
        super.init()
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didSendBodyData bytesSent: Int64,
                    totalBytesSent: Int64, totalBytesExpectedToSend: Int64) {
        report(totalBytesSent, totalBytesExpectedToSend)
    }
}

enum RemoteClient {
    /// One session for these calls. Its request timeout is the longest silence allowed: the Mac says nothing
    /// while it measures a clip, or while the coach thinks (30 to 90 s, 150 s at most).
    private static let urlSession: URLSession = {
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 600
        config.timeoutIntervalForResource = 3600
        config.waitsForConnectivity = false
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        return URLSession(configuration: config)
    }()

    /// Sends the sidecar, then the clip with the hit count, and reads what the Mac measured.
    /// A 422 that carries the clip's rows is "measured, not complete", not a failure.
    static func sendClip(clip: URL, sidecar: URL, address: String, token: String, played: Int?,
                         progress: @escaping @Sendable (Int64, Int64) -> Void) async throws -> ClipOutcome {
        guard let base = Uploader.baseURL(address) else {
            throw RemoteError(message: "Type your Mac's address first, in Upload to Mac: for example 192.168.1.20:8000.")
        }
        for file in [sidecar, clip] where !FileManager.default.fileExists(atPath: file.path) {
            throw RemoteError(message: "\(file.lastPathComponent) is not on the phone, so nothing was sent.")
        }

        let (sidecarData, sidecarStatus) = try await put(file: sidecar, base: base, token: token, played: nil,
                                                         watcher: nil)
        guard (200..<300).contains(sidecarStatus) else {
            let reply = try? JSONDecoder().decode(CaptureReply.self, from: sidecarData)
            throw RemoteError(message: refusal(status: sidecarStatus, detail: reply?.detail,
                                               lead: "The Mac did not take the sidecar \(sidecar.lastPathComponent)"))
        }

        let values = try? clip.resourceValues(forKeys: [.fileSizeKey])
        progress(0, Int64(values?.fileSize ?? 0))
        let (data, status) = try await put(file: clip, base: base, token: token, played: played,
                                           watcher: UploadWatcher(report: progress))
        let reply = try? JSONDecoder().decode(CaptureReply.self, from: data)
        if let reply, status == 201 || (status == 422 && reply.isMeasured) {
            return ClipOutcome(status: status, reply: reply)
        }
        throw RemoteError(message: refusal(status: status, detail: reply?.detail,
                                           lead: "The Mac did not take the clip \(clip.lastPathComponent)"))
    }

    /// Asks the coach for its cue. The Mac answers only when the turn is over, so this can take 30 to 90 s.
    static func coach(_ ask: CoachAsk, address: String, token: String, voice: Bool) async throws -> CoachReply {
        guard let base = Uploader.baseURL(address) else {
            throw RemoteError(message: "Type your Mac's address first, in Upload to Mac: for example 192.168.1.20:8000.")
        }
        var body = CoachBody(session: nil, hitIds: nil, rehearsal: false, voice: voice)
        switch ask {
        case .hits(let session, let ids):
            body.session = session
            body.hitIds = ids
        case .rehearsal:
            body.rehearsal = true
        }
        var request = URLRequest(url: base.appendingPathComponent("remote").appendingPathComponent("coach"))
        request.httpMethod = "POST"
        request.timeoutInterval = 300
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue(token, forHTTPHeaderField: "X-Ghost-Token")
        request.httpBody = try JSONEncoder().encode(body)

        let (data, response) = try await urlSession.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        let reply = try? JSONDecoder().decode(CoachReply.self, from: data)
        if let reply, status == 200, reply.ok != false {
            return reply
        }
        if status == 404 {
            throw RemoteError(message: "The Mac's service has no coach route for the phone (/remote/coach). "
                              + "Update the code on the Mac and start the service again.")
        }
        throw RemoteError(message: refusal(status: status, detail: reply?.detail, lead: "The coach gave no cue"))
    }

    /// The Mac's web page for a path the coach route returned, such as "/ghost#agent-heading". The web app
    /// runs on the same Mac as the service, on port 3000.
    static func webURL(address: String, path: String?) -> URL? {
        guard let path, path.hasPrefix("/"), !path.hasPrefix("//"),
              let base = Uploader.baseURL(address),
              let from = URLComponents(url: base, resolvingAgainstBaseURL: false),
              let host = from.host, !host.isEmpty else { return nil }
        var parts = URLComponents()
        parts.scheme = "http"
        parts.host = host
        parts.port = 3000
        guard let origin = parts.url?.absoluteString else { return nil }
        return URL(string: origin + path)
    }

    // MARK: - Pieces

    private static func put(file: URL, base: URL, token: String, played: Int?,
                            watcher: UploadWatcher?) async throws -> (Data, Int) {
        var url = base.appendingPathComponent("capture").appendingPathComponent(file.lastPathComponent)
        if let played, var parts = URLComponents(url: url, resolvingAgainstBaseURL: false) {
            parts.queryItems = [URLQueryItem(name: "played", value: String(played))]
            if let withCount = parts.url {
                url = withCount
            }
        }
        var request = URLRequest(url: url)
        request.httpMethod = "PUT"
        request.timeoutInterval = 600
        request.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        request.setValue(token, forHTTPHeaderField: "X-Ghost-Token")
        let (data, response) = try await urlSession.upload(for: request, fromFile: file, delegate: watcher)
        return (data, (response as? HTTPURLResponse)?.statusCode ?? 0)
    }

    /// Plain words for a call the Mac refused: what did not happen, then the Mac's own reason when it gave one.
    private static func refusal(status: Int, detail: String?, lead: String) -> String {
        if status == 401 {
            return "\(lead): the Mac refused the token. In Upload to Mac, type the same token as the Mac's "
                + "GHOST_CAPTURE_TOKEN."
        }
        if let detail, !detail.isEmpty {
            return "\(lead): \(detail) (the Mac answered \(status))."
        }
        if status == 404 {
            return "\(lead): the Mac's service has no such route. Update the code on the Mac and start the "
                + "service again."
        }
        if status == 0 {
            return "\(lead): the Mac did not answer."
        }
        return "\(lead): the Mac answered \(status)."
    }
}
