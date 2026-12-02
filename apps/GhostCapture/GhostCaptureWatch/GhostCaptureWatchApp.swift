import SwiftUI

/// The GhostCapture watch app: records the forearm's motion for each block that GhostCapture
/// films on the phone, and sends it to the phone. See the watch section of the README.
@main
struct GhostCaptureWatchApp: App {
    @StateObject private var recorder = WatchRecorder()

    var body: some Scene {
        WindowGroup {
            WatchView().environmentObject(recorder)
        }
    }
}
