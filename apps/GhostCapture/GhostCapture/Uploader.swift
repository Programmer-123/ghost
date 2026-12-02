import Foundation

/// Sends a clip and its sidecar to the Ghost server on your Mac.
///
/// This uses a route the server does not have yet: PUT /capture/{file}, one request per file,
/// with the file as the body and the shared token in the X-Ghost-Token header. The proposal
/// for the server side is in apps/GhostCapture/README.md. Until that route exists the button
/// reports the server's answer (404), and the share sheet or the Finder is the way to move files.
enum Uploader {
    struct UploadError: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    /// address: "192.168.1.20:8000" or a full http:// URL.
    static func baseURL(_ address: String) -> URL? {
        let trimmed = address.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        return URL(string: trimmed.hasPrefix("http") ? trimmed : "http://\(trimmed)")
    }

    /// Uploads the sidecar first (small), then the clip. Returns a short report.
    static func upload(clip: URL, sidecar: URL, address: String, token: String) async throws -> String {
        guard let base = baseURL(address) else {
            throw UploadError(message: "Type your Mac's address first, for example 192.168.1.20:8000.")
        }
        var sent: Int64 = 0
        for file in [sidecar, clip] {
            let url = base.appendingPathComponent("capture").appendingPathComponent(file.lastPathComponent)
            var request = URLRequest(url: url)
            request.httpMethod = "PUT"
            request.timeoutInterval = 600
            request.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
            request.setValue(token, forHTTPHeaderField: "X-Ghost-Token")
            let (_, response) = try await URLSession.shared.upload(for: request, fromFile: file)
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            guard (200..<300).contains(code) else {
                let hint = code == 404 ? " The Mac's server has no /capture route yet: use Share or the Finder." : ""
                throw UploadError(message: "The Mac answered \(code) for \(file.lastPathComponent).\(hint)")
            }
            let size = (try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize).flatMap { $0 } ?? 0
            sent += Int64(size)
        }
        let total = ByteCountFormatter.string(fromByteCount: sent, countStyle: .file)
        return "Sent \(clip.lastPathComponent) and its sidecar (\(total))."
    }
}
