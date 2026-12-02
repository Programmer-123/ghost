import AVFoundation
import AVKit
import SwiftUI
import UIKit

/// The live camera picture. The phone's volume buttons start and stop recording too
/// (iOS 17.2 and later), so you can press record with the phone already on the tripod.
struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession
    let onHardwareButton: () -> Void

    func makeUIView(context: Context) -> PreviewUIView {
        let view = PreviewUIView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspect
        if #available(iOS 17.2, *) {
            let interaction = AVCaptureEventInteraction { event in
                if event.phase == .ended { onHardwareButton() }
            }
            view.addInteraction(interaction)
        }
        return view
    }

    func updateUIView(_ uiView: PreviewUIView, context: Context) {}
}

final class PreviewUIView: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }

    var previewLayer: AVCaptureVideoPreviewLayer {
        // layerClass above makes this cast always succeed.
        layer as! AVCaptureVideoPreviewLayer  // swiftlint:disable:this force_cast
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        // The app runs in landscape right only, which is the back camera's own orientation.
        if let connection = previewLayer.connection, connection.isVideoRotationAngleSupported(0) {
            connection.videoRotationAngle = 0
        }
    }
}
