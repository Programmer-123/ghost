import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var camera: CameraController
    @EnvironmentObject private var watch: WatchLink
    // Where the framing lines sit, as a fraction of the picture's height (kept between launches).
    @AppStorage("serviceLineY") private var serviceLineY = 0.40
    @AppStorage("tinY") private var tinY = 0.70
    @AppStorage("macAddress") private var macAddress = ""
    @AppStorage("uploadToken") private var uploadToken = ""
    // The phone as the remote (RemoteFlow.swift). Off is exactly the old behaviour: nothing is sent by itself.
    @AppStorage(RemoteKeys.sendAfterStop) private var sendAfterStop = true
    @StateObject private var remote = RemoteFlow()
    @State private var showUpload = false
    @State private var uploadReport = ""
    @State private var uploading = false

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            CameraPreview(session: camera.session) { remote.recordPressed(camera) }
                .ignoresSafeArea()
            FramingOverlay(serviceLineY: $serviceLineY, tinY: $tinY)
                .ignoresSafeArea()
            HStack(alignment: .top, spacing: 12) {
                leftPanel
                Spacer(minLength: 0)
                rightPanel
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
        }
        .onAppear {
            camera.start()
            watch.attach(to: camera)
            remote.attach(camera)
        }
        .onChange(of: camera.lastClip) { _, clip in clipSaved(clip) }
        .sheet(isPresented: $showUpload) { uploadSheet }
        .sheet(isPresented: $remote.showing, onDismiss: { remote.sheetClosed() }) { RemoteSheet(flow: remote) }
    }

    /// A clip was just saved. With "Send to Mac after Stop" on, the hit count sheet comes up by itself.
    private func clipSaved(_ clip: URL?) {
        guard sendAfterStop, !showUpload, let clip, let sidecar = camera.lastSidecar else { return }
        remote.clipFinished(clip: clip, sidecar: sidecar)
    }

    // MARK: - Left: what is being recorded

    private var leftPanel: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(camera.formatText).font(.caption.bold())
            if let warning = camera.formatWarning {
                Text(warning).font(.caption).foregroundStyle(.yellow)
            }
            Text(camera.audioText).font(.caption2)
            // After a spoken cue: is the microphone back as the camera set it? (CueSpeaker.swift)
            if let problem = remote.micProblem {
                Text(problem).font(.caption2.bold()).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
            } else if let note = remote.micNote {
                Text(note).font(.caption2).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            HStack(spacing: 8) {
                Picker("Shutter", selection: $camera.shutter) {
                    ForEach(Shutter.allCases) { s in Text("\(s.label) s").tag(s) }
                }
                .pickerStyle(.menu)
                .disabled(camera.isLocked || camera.isRecording)
                Text("\(camera.exposureText)  \(camera.isoText)").font(.caption.monospacedDigit())
            }
            Button(camera.isLocked ? "Unlock" : "Lock exposure, focus, white balance") { camera.toggleLock() }
                .buttonStyle(.borderedProminent)
                .tint(camera.isLocked ? .cyan : .gray)
                .disabled(camera.isRecording)
                .font(.caption.bold())
            HStack(spacing: 6) {
                Text("Block").font(.caption)
                TextField("B01", text: $camera.blockName)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 90)
                    .autocorrectionDisabled()
                    .textInputAutocapitalization(.characters)
                    .disabled(camera.isRecording)
            }
            Text("Trial blocks: T01 to T20 only, never the condition.").font(.caption2).foregroundStyle(.secondary)
            watchRow
            if let error = camera.errorText {
                Text(error).font(.caption).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
            lastClipRow
        }
        .padding(10)
        .frame(maxWidth: 330, alignment: .leading)
        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 12))
    }

    /// The GhostCapture watch app: off by default, so Sensor Logger stays the fallback.
    private var watchRow: some View {
        HStack(spacing: 6) {
            Toggle("Watch", isOn: $watch.enabled)
                .toggleStyle(.switch)
                .labelsHidden()
                .disabled(camera.isRecording)
                .accessibilityLabel("Record the watch with each clip")
            Text(watch.status)
                .font(.caption2)
                .foregroundStyle(watchColor)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var watchColor: Color {
        switch watch.level {
        case .off: return .secondary
        case .warning: return .yellow
        case .ready: return .green
        case .recording: return .red
        }
    }

    @ViewBuilder private var lastClipRow: some View {
        if let clip = camera.lastClip, let sidecar = camera.lastSidecar {
            VStack(alignment: .leading, spacing: 4) {
                Text("Last clip: \(camera.lastSummary)").font(.caption2)
                HStack {
                    ShareLink(items: [clip, sidecar] + watch.shareItems(forClip: clip)) {
                        Label("Share", systemImage: "square.and.arrow.up")
                    }
                    Button { showUpload = true } label: { Label("Upload to Mac", systemImage: "laptopcomputer") }
                }
                .font(.caption.bold())
                .disabled(camera.isRecording)
            }
        }
    }

    // MARK: - Right: record

    private var rightPanel: some View {
        VStack(spacing: 10) {
            Text(timeText).font(.title2.monospacedDigit().bold())
                .foregroundStyle(camera.isRecording ? .red : .white)
            Button { remote.recordPressed(camera) } label: {
                ZStack {
                    Circle().stroke(.white, lineWidth: 4).frame(width: 84, height: 84)
                    if camera.isRecording {
                        RoundedRectangle(cornerRadius: 6).fill(.red).frame(width: 34, height: 34)
                    } else {
                        Circle().fill(.red).frame(width: 70, height: 70)
                    }
                }
            }
            .accessibilityLabel(camera.isRecording ? "Stop recording" : "Start recording")
            .disabled(!camera.isReady)
            Text("Volume buttons also record").font(.caption2).foregroundStyle(.secondary)
            Spacer(minLength: 0)
            VStack(alignment: .trailing, spacing: 2) {
                Text(ByteCountFormatter.string(fromByteCount: camera.freeBytes, countStyle: .file) + " free")
                Text("Phone: \(thermalText)").foregroundStyle(thermalColor)
            }
            .font(.caption2)
        }
        .padding(10)
        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 12))
    }

    private var timeText: String {
        let s = Int(camera.elapsed)
        let limit = Int(CameraController.maxBlockSeconds)
        return String(format: "%d:%02d / %d:%02d", s / 60, s % 60, limit / 60, limit % 60)
    }

    private var thermalText: String {
        switch camera.thermal {
        case .nominal: return "cool"
        case .fair: return "warm"
        case .serious: return "hot"
        case .critical: return "too hot, stopping"
        @unknown default: return "unknown"
        }
    }

    private var thermalColor: Color {
        switch camera.thermal {
        case .nominal: return .green
        case .fair: return .yellow
        default: return .red
        }
    }

    // MARK: - Upload sheet

    private var uploadSheet: some View {
        NavigationStack {
            Form {
                Section("Your Mac") {
                    TextField("Address, for example 192.168.1.20:8000", text: $macAddress)
                        .keyboardType(.URL)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.never)
                    SecureField("Upload token", text: $uploadToken)
                }
                RemoteSettingsSection(sendAfterStop: $sendAfterStop, flow: remote)
                Section {
                    Button(uploading ? "Sending…" : "Send the last clip and its sidecar") { send() }
                        .disabled(uploading || camera.lastClip == nil)
                    if !uploadReport.isEmpty { Text(uploadReport).font(.footnote) }
                } footer: {
                    Text("This button sends the last clip and says only whether the Mac took it. Start the Mac's service first (see the GhostCapture README). Share and the Finder always work.")
                }
            }
            .navigationTitle("Upload to Mac")
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { showUpload = false } } }
        }
    }

    private func send() {
        guard let clip = camera.lastClip, let sidecar = camera.lastSidecar else { return }
        uploading = true
        uploadReport = ""
        Task {
            do {
                let report = try await Uploader.upload(clip: clip, sidecar: sidecar, address: macAddress,
                                                       token: uploadToken)
                await MainActor.run { uploadReport = report }
            } catch {
                await MainActor.run { uploadReport = error.localizedDescription }
            }
            await MainActor.run { uploading = false }
        }
    }
}

/// Guide lines to line up with the front wall: drag each one onto the service line and the
/// tin, so every session is framed the same way. The middle line marks the centre of the court.
struct FramingOverlay: View {
    @Binding var serviceLineY: Double
    @Binding var tinY: Double

    var body: some View {
        GeometryReader { geo in
            ZStack {
                Rectangle().fill(Color.white.opacity(0.35))
                    .frame(width: 1, height: geo.size.height)
                    .position(x: geo.size.width / 2, y: geo.size.height / 2)
                    .allowsHitTesting(false)
                GuideLine(label: "service line", fraction: $serviceLineY, size: geo.size, frame: geo.frame(in: .global))
                GuideLine(label: "tin", fraction: $tinY, size: geo.size, frame: geo.frame(in: .global))
            }
        }
    }
}

struct GuideLine: View {
    let label: String
    @Binding var fraction: Double
    let size: CGSize
    let frame: CGRect

    var body: some View {
        let cyan = Color(red: 0x5B / 255, green: 0xE7 / 255, blue: 0xF0 / 255)
        ZStack(alignment: .leading) {
            Rectangle().fill(cyan.opacity(0.85)).frame(height: 2)
            Text(label).font(.caption2.bold()).foregroundStyle(cyan)
                .padding(.horizontal, 6).background(.black.opacity(0.6), in: Capsule())
                .offset(x: size.width * 0.40, y: -12)
        }
        .frame(width: size.width, height: 32)
        .contentShape(Rectangle())
        .position(x: size.width / 2, y: fraction * size.height)
        .gesture(
            DragGesture(minimumDistance: 0, coordinateSpace: .global)
                .onChanged { value in
                    let y = (value.location.y - frame.minY) / max(size.height, 1)
                    fraction = min(max(y, 0.02), 0.98)
                }
        )
        .accessibilityLabel("\(label) guide")
    }
}
