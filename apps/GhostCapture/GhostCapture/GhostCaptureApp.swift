import SwiftUI

@main
struct GhostCaptureApp: App {
    @StateObject private var camera = CameraController()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(camera)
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
