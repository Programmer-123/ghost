import AVFoundation
import Combine
import CoreMedia
import UIKit

/// Shutter speeds offered. 1/1000 s is the default: fast enough to freeze the ball in most frames.
enum Shutter: Int, CaseIterable, Identifiable {
    case s500 = 500, s750 = 750, s1000 = 1000, s1500 = 1500, s2000 = 2000

    var id: Int { rawValue }
    var label: String { "1/\(rawValue)" }
    var time: CMTime { CMTime(value: 1, timescale: CMTimeScale(rawValue)) }
}

/// Owns the camera, the microphone and the recording. Three queues:
/// - sessionQueue: setting up and changing the camera (slow calls, never on the main thread)
/// - dataQueue: every video frame and audio buffer, and the file writer
/// - main: what the screen shows (@Published values are only changed there)
final class CameraController: NSObject, ObservableObject {
    static let maxBlockSeconds: Double = 240  // blocks of up to 4 minutes
    static let minFreeBytes: Int64 = 1_000_000_000  // stop before the phone fills up

    // ---- what the screen shows (main thread only) ----
    @Published var isRecording = false
    @Published var isReady = false
    @Published var elapsed: Double = 0
    @Published var formatText = "Starting the camera…"
    @Published var formatWarning: String?
    @Published var audioText = ""
    @Published var shutter: Shutter = .s1000 { didSet { applyShutter() } }
    @Published var isoText = ""
    @Published var exposureText = ""
    @Published var isLocked = false
    @Published var freeBytes: Int64 = 0
    @Published var thermal: ProcessInfo.ThermalState = .nominal
    @Published var blockName = "B01"
    @Published var lastClip: URL?
    @Published var lastSidecar: URL?
    @Published var lastSummary = ""
    @Published var errorText: String?

    // ---- the watch app (WatchLink sets these; recording never depends on them) ----
    /// Called on the main thread when a recording starts and stops, with the clip's base name
    /// (GC_<stamp>_<block>, the .mov without its extension) and the block or the stop reason.
    /// What onRecordingStart returns goes in that clip's sidecar as "watch".
    var onRecordingStart: ((_ base: String, _ block: String) -> SidecarWatch?)?
    var onRecordingStop: ((_ base: String, _ reason: String) -> Void)?
    private var currentBase: String?  // main thread
    private var watchNotes: [String: SidecarWatch] = [:]  // dataQueue only: clip base name -> its "watch"

    /// The clock every frame's and sound's time stamp is on (the sidecar's first_video_pts_s
    /// and first_audio_pts_s). Safe to read from any thread.
    var captureClock: CMClock {
        clockLock.lock()
        defer { clockLock.unlock() }
        return syncClock ?? CMClockGetHostTimeClock()
    }
    private var syncClock: CMClock?
    private let clockLock = NSLock()

    let session = AVCaptureSession()

    private let sessionQueue = DispatchQueue(label: "ghostcapture.session")
    private let dataQueue = DispatchQueue(label: "ghostcapture.data", qos: .userInitiated)
    private let videoOutput = AVCaptureVideoDataOutput()
    private let audioOutput = AVCaptureAudioDataOutput()
    private var videoDevice: AVCaptureDevice?
    private var observers: [NSKeyValueObservation] = []
    private var timer: Timer?
    private var startDate: Date?
    private var configured = false

    // Set on sessionQueue before recording starts; read on dataQueue while recording.
    private var formatInfo: (width: Int, height: Int, fps: Double, maxFps: Double, pixel: String, note: String?)?
    private var audioInfo: AudioInfo?

    // ---- recording state (dataQueue only) ----
    private enum RecState { case idle, starting, recording, finishing }
    private var state: RecState = .idle
    private var writer: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var audioInput: AVAssetWriterInput?
    private var codec = "hevc"
    private var firstVideoPTS = CMTime.invalid
    private var lastVideoPTS = CMTime.invalid
    private var firstAudioPTS = CMTime.invalid
    private var frameTimesUs: [Int64] = []
    private var drops: [DroppedFrame] = []
    private var droppedByCamera = 0
    private var droppedByWriter = 0
    private var lastAudioFormat: AudioStreamBasicDescription?
    private var pending: (block: String, shutter: Shutter, started: Date, thermal: String, free: Int64,
                          offset: Double, gapUs: Double, stoppedBy: String)?
    private var exposureAtStart: ExposureInfo?

    // MARK: - Start up

    func start() {
        guard !configured else { return }
        configured = true
        Task {
            let video = await AVCaptureDevice.requestAccess(for: .video)
            let audio = await AVCaptureDevice.requestAccess(for: .audio)
            guard video, audio else {
                await MainActor.run {
                    self.errorText = "GhostCapture needs the camera and the microphone. Allow both in Settings > Privacy & Security."
                }
                return
            }
            self.sessionQueue.async { self.configureSession() }
        }
        startTimer()
        NotificationCenter.default.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session,
                                               queue: .main) { [weak self] note in
            let err = note.userInfo?[AVCaptureSessionErrorKey] as? NSError
            self?.errorText = "Camera error: \(err?.localizedDescription ?? "unknown")"
            if self?.isRecording == true { self?.stopRecording(reason: "camera error") }
        }
        NotificationCenter.default.addObserver(forName: AVCaptureSession.wasInterruptedNotification, object: session,
                                               queue: .main) { [weak self] _ in
            if self?.isRecording == true { self?.stopRecording(reason: "camera interrupted") }
        }
    }

    private func configureSession() {
        let audioDescription = configureAudioSession()
        session.beginConfiguration()
        session.automaticallyConfiguresApplicationAudioSession = false
        session.sessionPreset = .inputPriority
        defer { session.commitConfiguration() }

        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input) else {
            publish { $0.errorText = "No back camera found." }
            return
        }
        session.addInput(input)
        videoDevice = device

        var windNoise = "not offered"
        if let mic = AVCaptureDevice.default(for: .audio), let micInput = try? AVCaptureDeviceInput(device: mic),
           session.canAddInput(micInput) {
            session.addInput(micInput)
            if #available(iOS 18.0, *), micInput.isWindNoiseRemovalSupported {
                micInput.isWindNoiseRemovalEnabled = false
                windNoise = "off"
            }
        } else {
            publish { $0.errorText = "No microphone found: the clip will have no sound, and the sound times every hit." }
        }

        videoOutput.alwaysDiscardsLateVideoFrames = false  // queue late frames instead of dropping them
        videoOutput.setSampleBufferDelegate(self, queue: dataQueue)
        if session.canAddOutput(videoOutput) { session.addOutput(videoOutput) }
        audioOutput.setSampleBufferDelegate(self, queue: dataQueue)
        if session.canAddOutput(audioOutput) { session.addOutput(audioOutput) }

        do {
            try chooseFormat(device)
        } catch {
            publish { $0.errorText = "Could not set the camera format: \(error.localizedDescription)" }
        }
        if let connection = videoOutput.connection(with: .video) {
            if connection.isVideoRotationAngleSupported(0) { connection.videoRotationAngle = 0 }  // landscape right
            if connection.isVideoStabilizationSupported { connection.preferredVideoStabilizationMode = .off }
        }
        audioInfo = audioDescription.map { info in
            var a = info
            a.windNoiseRemoval = windNoise
            return a
        }
        observeExposure(device)
        sessionQueue.async {
            self.session.startRunning()
            let clock = self.session.synchronizationClock
            self.clockLock.lock()
            self.syncClock = clock
            self.clockLock.unlock()
            self.publish { $0.isReady = self.session.isRunning }
        }
    }

    /// 1920x1080 at the highest frame rate (240 fps on iPhone 8 and later). If the phone has no
    /// such format, the best high-frame-rate format is used and the screen says so.
    private func chooseFormat(_ device: AVCaptureDevice) throws {
        func maxFps(_ f: AVCaptureDevice.Format) -> Double {
            f.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0
        }
        func dims(_ f: AVCaptureDevice.Format) -> CMVideoDimensions {
            CMVideoFormatDescriptionGetDimensions(f.formatDescription)
        }
        func isVideoRange(_ f: AVCaptureDevice.Format) -> Bool {
            CMFormatDescriptionGetMediaSubType(f.formatDescription) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        }
        let hd = device.formats.filter { dims($0).width == 1920 && dims($0).height == 1080 }
        let ranked: ([AVCaptureDevice.Format]) -> AVCaptureDevice.Format? = { formats in
            formats.max { a, b in
                if maxFps(a) != maxFps(b) { return maxFps(a) < maxFps(b) }
                if isVideoRange(a) != isVideoRange(b) { return !isVideoRange(a) }
                return Int(dims(a).width) * Int(dims(a).height) < Int(dims(b).width) * Int(dims(b).height)
            }
        }
        var note: String?
        var chosen = ranked(hd)
        if chosen == nil || maxFps(chosen!) < 239 {
            if let best = ranked(device.formats) {
                let d = dims(best)
                note = "This phone has no 1920x1080 at 240 fps. Recording \(d.width)x\(d.height) at \(Int(maxFps(best))) fps instead."
                chosen = best
            }
        }
        guard let format = chosen,
              let range = format.videoSupportedFrameRateRanges.max(by: { $0.maxFrameRate < $1.maxFrameRate }) else {
            throw NSError(domain: "GhostCapture", code: 1, userInfo: [NSLocalizedDescriptionKey: "no video format"])
        }
        try device.lockForConfiguration()
        device.activeFormat = format
        device.activeVideoMinFrameDuration = range.minFrameDuration
        device.activeVideoMaxFrameDuration = range.minFrameDuration
        if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
        if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
        device.activeMaxExposureDuration = clampedShutter(Shutter.s1000.time, format)
        device.unlockForConfiguration()

        // A pixel format the HEVC encoder takes directly (no conversion at 240 fps).
        let subtype = CMFormatDescriptionGetMediaSubType(format.formatDescription)
        if videoOutput.availableVideoPixelFormatTypes.contains(subtype) {
            videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: subtype]
        }

        let d = dims(format)
        let fps = range.maxFrameRate
        formatInfo = (Int(d.width), Int(d.height), fps, maxFps(format), fourCC(subtype), note)
        publish {
            $0.formatText = "\(d.width)x\(d.height) at \(Int(fps.rounded())) fps, back wide camera"
            $0.formatWarning = note
        }
    }

    private func clampedShutter(_ t: CMTime, _ format: AVCaptureDevice.Format) -> CMTime {
        CMTimeClampToRange(t, range: CMTimeRange(start: format.minExposureDuration,
                                                 end: format.maxExposureDuration))
    }

    // MARK: - Sound: as raw as iOS allows

    /// Measurement mode turns off the automatic gain and the voice processing on the built-in
    /// microphone. The stock Camera app keeps them on, and its gain seems to duck after a loud
    /// sound, which blurs the timing of the next one.
    private func configureAudioSession() -> AudioInfo? {
        let s = AVAudioSession.sharedInstance()
        var dataSource: String?
        var pattern: String?
        do {
            try s.setCategory(.record, mode: .measurement, options: [])
            try s.setPreferredSampleRate(48_000)
            if let mic = s.availableInputs?.first(where: { $0.portType == .builtInMic }) {
                try s.setPreferredInput(mic)
                // The back microphone faces the court when the phone films you from behind.
                if let back = mic.dataSources?.first(where: { $0.orientation == .back }) {
                    if back.supportedPolarPatterns?.contains(.omnidirectional) == true {
                        try back.setPreferredPolarPattern(.omnidirectional)
                    }
                    try mic.setPreferredDataSource(back)
                }
            }
            try s.setActive(true)
        } catch {
            publish { $0.errorText = "Sound set-up failed: \(error.localizedDescription)" }
        }
        let input = s.currentRoute.inputs.first
        if let ds = input?.selectedDataSource {
            dataSource = ds.dataSourceName
            pattern = ds.selectedPolarPattern?.rawValue
        }
        let info = AudioInfo(
            sampleRateHz: s.sampleRate,
            channels: max(1, s.inputNumberOfChannels),
            format: "lpcm_s16le",
            sessionCategory: s.category.rawValue,
            sessionMode: s.mode.rawValue,
            input: input.map { "\($0.portName) (\($0.portType.rawValue))" } ?? "none",
            dataSource: dataSource,
            polarPattern: pattern,
            inputGain: s.isInputGainSettable ? Double(s.inputGain) : nil,
            inputGainSettable: s.isInputGainSettable,
            windNoiseRemoval: "not offered"
        )
        let modeName = s.mode == .measurement ? "measurement mode (no automatic gain)" : s.mode.rawValue
        publish { $0.audioText = "Sound: \(Int(s.sampleRate)) Hz, \(modeName), \(dataSource ?? "default") mic" }
        return info
    }

    // MARK: - Exposure

    private func observeExposure(_ device: AVCaptureDevice) {
        let update: (AVCaptureDevice) -> Void = { [weak self] d in
            let shutter = CMTimeGetSeconds(d.exposureDuration)
            let text = shutter > 0 ? "1/\(Int((1 / shutter).rounded())) s" : "?"
            let iso = Int(d.iso.rounded())
            self?.publish {
                $0.isoText = "ISO \(iso)"
                $0.exposureText = text
            }
        }
        observers = [
            device.observe(\.iso, options: [.initial, .new]) { d, _ in update(d) },
            device.observe(\.exposureDuration, options: [.new]) { d, _ in update(d) },
        ]
    }

    /// Before Lock: auto exposure, but never a slower shutter than the one picked.
    private func applyShutter() {
        let picked = shutter
        sessionQueue.async { [weak self] in
            guard let self, let device = self.videoDevice, !self.isLockedNow else { return }
            do {
                try device.lockForConfiguration()
                if device.exposureMode == .continuousAutoExposure || device.exposureMode == .autoExpose {
                    device.activeMaxExposureDuration = self.clampedShutter(picked.time, device.activeFormat)
                }
                device.unlockForConfiguration()
            } catch {
                self.publish { $0.errorText = "Could not change the shutter: \(error.localizedDescription)" }
            }
        }
    }

    private var isLockedNow = false  // sessionQueue's copy of isLocked

    /// Lock: the picked shutter exactly, the ISO that keeps today's brightness, and focus and
    /// white balance frozen, until Unlock or the app closes.
    func toggleLock() {
        let picked = shutter
        let lock = !isLocked
        sessionQueue.async { [weak self] in
            guard let self, let device = self.videoDevice else { return }
            do {
                try device.lockForConfiguration()
                defer { device.unlockForConfiguration() }
                if lock {
                    let duration = self.clampedShutter(picked.time, device.activeFormat)
                    let now = CMTimeGetSeconds(device.exposureDuration)
                    let wanted = CMTimeGetSeconds(duration)
                    var iso = device.iso * Float(now / wanted)  // same light: ISO x shutter stays the same
                    iso = min(max(iso, device.activeFormat.minISO), device.activeFormat.maxISO)
                    if device.isExposureModeSupported(.custom) {
                        device.setExposureModeCustom(duration: duration, iso: iso, completionHandler: nil)
                    }
                    if device.isFocusModeSupported(.locked) { device.focusMode = .locked }
                    if device.isWhiteBalanceModeSupported(.locked) { device.whiteBalanceMode = .locked }
                    let dark = iso >= device.activeFormat.maxISO
                    self.publish {
                        if dark { $0.errorText = "Too dark for \(picked.label) s even at the highest ISO: the clip will be dark." }
                    }
                } else {
                    if device.isExposureModeSupported(.continuousAutoExposure) {
                        device.exposureMode = .continuousAutoExposure
                        device.activeMaxExposureDuration = self.clampedShutter(picked.time, device.activeFormat)
                    }
                    if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
                    if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
                        device.whiteBalanceMode = .continuousAutoWhiteBalance
                    }
                }
                self.isLockedNow = lock
                self.publish { $0.isLocked = lock }
            } catch {
                self.publish { $0.errorText = "Could not lock the camera: \(error.localizedDescription)" }
            }
        }
    }

    private func currentExposure(_ picked: Shutter) -> ExposureInfo? {
        guard let d = videoDevice else { return nil }
        return ExposureInfo(
            shutterS: CMTimeGetSeconds(d.exposureDuration),
            shutterLabel: picked.label,
            iso: Double(d.iso),
            isoMin: Double(d.activeFormat.minISO),
            isoMax: Double(d.activeFormat.maxISO),
            exposureLocked: d.exposureMode == .custom || d.exposureMode == .locked,
            focusLocked: d.focusMode == .locked,
            whiteBalanceLocked: d.whiteBalanceMode == .locked,
            lensPosition: Double(d.lensPosition)
        )
    }

    // MARK: - Recording

    func toggleRecording() {
        if isRecording { stopRecording(reason: "button") } else { startRecording() }
    }

    func startRecording() {
        guard isReady, !isRecording else { return }
        let block = blockName.trimmingCharacters(in: .whitespacesAndNewlines)
        let picked = shutter
        let free = Self.freeSpace()
        guard free > Self.minFreeBytes else {
            errorText = "Less than 1 GB free on the phone. Free some space first."
            return
        }
        errorText = nil
        isRecording = true
        elapsed = 0
        startDate = Date()
        let thermalNow = Self.thermalName(ProcessInfo.processInfo.thermalState)
        let (offset, gap) = hostToUTC()
        let stamp = Self.fileStamp(Date())
        let safeBlock = block.isEmpty ? "block" : block.replacingOccurrences(of: "/", with: "-")
        let base = "GC_\(stamp)_\(safeBlock)"
        dataQueue.async { [self] in
            guard state == .idle else { return }
            let url = Self.documents.appendingPathComponent("\(base).mov")
            do {
                let w = try AVAssetWriter(outputURL: url, fileType: .mov)
                let video = makeVideoInput()
                let audio = makeAudioInput()
                guard w.canAdd(video) else { throw NSError(domain: "GhostCapture", code: 2, userInfo: [NSLocalizedDescriptionKey: "cannot add video"]) }
                w.add(video)
                if let audio, w.canAdd(audio) { w.add(audio) }
                writer = w
                videoInput = video
                audioInput = w.inputs.contains(where: { $0 === audio }) ? audio : nil
            } catch {
                publish {
                    $0.errorText = "Could not start the file: \(error.localizedDescription)"
                    $0.isRecording = false
                    $0.endWatchRecording(reason: "the clip did not start")
                }
                return
            }
            firstVideoPTS = .invalid
            lastVideoPTS = .invalid
            firstAudioPTS = .invalid
            frameTimesUs = []
            frameTimesUs.reserveCapacity(Int(Self.maxBlockSeconds * 240) + 100)
            drops = []
            droppedByCamera = 0
            droppedByWriter = 0
            exposureAtStart = currentExposure(picked)
            pending = (block, picked, Date(), thermalNow, free, offset, gap, "button")
            state = .starting
        }
        currentBase = base
        if let note = onRecordingStart?(base, block) {
            dataQueue.async { [self] in watchNotes[base] = note }
        }
    }

    /// Tells the watch link the clip is over (main thread). Does nothing when the watch is off.
    private func endWatchRecording(reason: String) {
        guard let base = currentBase else { return }
        currentBase = nil
        onRecordingStop?(base, reason)
    }

    func stopRecording(reason: String) {
        guard isRecording else { return }
        isRecording = false
        endWatchRecording(reason: reason)
        let thermalEnd = Self.thermalName(ProcessInfo.processInfo.thermalState)
        dataQueue.async { [self] in
            guard state == .starting || state == .recording, let w = writer else { return }
            if state == .starting {  // stopped before the first frame arrived
                state = .idle
                w.cancelWriting()
                writer = nil
                return
            }
            state = .finishing
            pending?.stoppedBy = reason
            videoInput?.markAsFinished()
            audioInput?.markAsFinished()
            // No endSession: the file then ends where its last frame and last sound end.
            w.finishWriting { [self] in
                dataQueue.async { [self] in
                    finish(writer: w, thermalEnd: thermalEnd)
                }
            }
        }
    }

    private func finish(writer w: AVAssetWriter, thermalEnd: String) {
        let watchNote = watchNotes.removeValue(forKey: w.outputURL.deletingPathExtension().lastPathComponent)
        defer {
            state = .idle
            writer = nil
            videoInput = nil
            audioInput = nil
        }
        guard w.status == .completed, let p = pending, let f = formatInfo else {
            publish { $0.errorText = "The clip did not save: \(w.error?.localizedDescription ?? "unknown error")" }
            return
        }
        let movURL = w.outputURL
        let jsonURL = movURL.deletingPathExtension().appendingPathExtension("json")
        let duration = lastVideoPTS.isValid && firstVideoPTS.isValid
            ? CMTimeGetSeconds(CMTimeSubtract(lastVideoPTS, firstVideoPTS)) + 1.0 / max(f.fps, 1) : 0
        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        let videoPts = CMTimeGetSeconds(firstVideoPTS)
        let audioPts: Double? = firstAudioPTS.isValid ? CMTimeGetSeconds(firstAudioPTS) : nil
        var audio = audioInfo ?? AudioInfo(sampleRateHz: 0, channels: 0, format: "none", sessionCategory: "",
                                           sessionMode: "", input: "none", dataSource: nil, polarPattern: nil,
                                           inputGain: nil, inputGainSettable: false, windNoiseRemoval: "not offered")
        if let asbd = lastAudioFormat {  // what actually arrived beats what was asked for
            audio.sampleRateHz = asbd.mSampleRate
            audio.channels = Int(asbd.mChannelsPerFrame)
        }
        if audioInput == nil { audio.format = "none" }
        let sidecar = Sidecar(
            appVersion: (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "?",
            block: p.block,
            videoFile: movURL.lastPathComponent,
            deviceModel: SidecarWriter.deviceModel(),
            iosVersion: UIDevice.current.systemVersion,
            video: VideoInfo(width: f.width, height: f.height, fps: f.fps, formatMaxFps: f.maxFps, codec: codec,
                             pixelFormat: f.pixel, lens: "back wide (builtInWideAngleCamera)",
                             fieldOfViewDeg: Double(videoDevice?.activeFormat.videoFieldOfView ?? 0),
                             orientation: "landscape_right", stabilization: "off", formatNote: f.note),
            exposure: exposureAtStart ?? ExposureInfo(shutterS: 0, shutterLabel: p.shutter.label, iso: 0, isoMin: 0,
                                                      isoMax: 0, exposureLocked: false, focusLocked: false,
                                                      whiteBalanceLocked: false, lensPosition: 0),
            audio: audio,
            clock: ClockInfo(firstVideoFrameUtcMs: (videoPts + p.offset) * 1000,
                             firstAudioSampleUtcMs: audioPts.map { ($0 + p.offset) * 1000 },
                             hostToUtcOffsetS: p.offset, pairingGapUs: p.gapUs,
                             clock: "capture session synchronization clock (host time)",
                             firstVideoPtsS: videoPts, firstAudioPtsS: audioPts),
            recording: RecordingInfo(startedUtc: fmt.string(from: p.started), durationS: duration,
                                     stoppedBy: p.stoppedBy, thermalStart: p.thermal, thermalEnd: thermalEnd,
                                     freeBytesStart: p.free, freeBytesEnd: Self.freeSpace()),
            frames: FrameInfo(count: frameTimesUs.count, droppedByCamera: droppedByCamera,
                              droppedByWriter: droppedByWriter, dropped: drops, frameTimesUs: frameTimesUs),
            watch: watchNote
        )
        do {
            try SidecarWriter.write(sidecar, to: jsonURL)
        } catch {
            publish { $0.errorText = "The clip saved but its sidecar did not: \(error.localizedDescription)" }
        }
        let summary = String(format: "%@: %.1f s, %ld frames, %ld dropped", p.block, duration, frameTimesUs.count,
                             droppedByCamera + droppedByWriter)
        publish {
            $0.lastClip = movURL
            $0.lastSidecar = jsonURL
            $0.lastSummary = summary
            $0.blockName = Self.nextBlockName(p.block)
        }
    }

    private func makeVideoInput() -> AVAssetWriterInput {
        var settings: [String: Any]?
        if videoOutput.availableVideoCodecTypesForAssetWriter(writingTo: .mov).contains(.hevc) {
            settings = videoOutput.recommendedVideoSettings(forVideoCodecType: .hevc, assetWriterOutputFileType: .mov)
            codec = "hevc"
        }
        if settings == nil {
            settings = videoOutput.recommendedVideoSettingsForAssetWriter(writingTo: .mov)
            codec = "h264"
        }
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.expectsMediaDataInRealTime = true
        return input
    }

    /// Uncompressed 16-bit sound, so the start of each hit is not smeared by compression.
    private func makeAudioInput() -> AVAssetWriterInput? {
        let rate = lastAudioFormat?.mSampleRate ?? 48_000
        let channels = Int(lastAudioFormat?.mChannelsPerFrame ?? 1)
        guard rate > 0, channels > 0 else { return nil }
        var layout = AudioChannelLayout()
        layout.mChannelLayoutTag = channels == 1 ? kAudioChannelLayoutTag_Mono : kAudioChannelLayoutTag_Stereo
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: rate,
            AVNumberOfChannelsKey: min(channels, 2),
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false,
            AVChannelLayoutKey: Data(bytes: &layout, count: MemoryLayout<AudioChannelLayout>.size),
        ]
        let input = AVAssetWriterInput(mediaType: .audio, outputSettings: settings)
        input.expectsMediaDataInRealTime = true
        return input
    }

    /// Pairs the capture clock with UTC. The pair with the shortest read-out wins.
    private func hostToUTC() -> (offset: Double, gapUs: Double) {
        let clock = session.synchronizationClock ?? CMClockGetHostTimeClock()
        var best = (offset: 0.0, gap: Double.infinity)
        for _ in 0..<7 {
            let a = Date().timeIntervalSince1970
            let host = CMTimeGetSeconds(CMClockGetTime(clock))
            let b = Date().timeIntervalSince1970
            if b - a < best.gap { best = ((a + b) / 2 - host, b - a) }
        }
        return (best.offset, best.gap * 1e6)
    }

    // MARK: - Status line

    private func startTimer() {
        refreshStatus()
        timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            self?.refreshStatus()
        }
    }

    private func refreshStatus() {
        freeBytes = Self.freeSpace()
        thermal = ProcessInfo.processInfo.thermalState
        guard isRecording, let start = startDate else { return }
        elapsed = Date().timeIntervalSince(start)
        if elapsed >= Self.maxBlockSeconds {
            stopRecording(reason: "4 minute limit")
        } else if freeBytes < Self.minFreeBytes {
            stopRecording(reason: "phone storage nearly full")
        } else if thermal == .critical {
            stopRecording(reason: "phone too hot")
        }
    }

    // MARK: - Helpers

    private func publish(_ change: @escaping (CameraController) -> Void) {
        DispatchQueue.main.async { change(self) }
    }

    static let documents: URL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]

    static func freeSpace() -> Int64 {
        let values = try? documents.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage ?? 0
    }

    static func thermalName(_ s: ProcessInfo.ThermalState) -> String {
        switch s {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    static func fileStamp(_ date: Date) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = TimeZone(identifier: "UTC")
        f.dateFormat = "yyyyMMdd'T'HHmmss'Z'"
        return f.string(from: date)
    }

    /// B01 -> B02, T07 -> T08. A name without a number at the end stays as it is.
    static func nextBlockName(_ name: String) -> String {
        let digits = name.reversed().prefix { $0.isNumber }
        guard !digits.isEmpty, let n = Int(String(digits.reversed())) else { return name }
        let stem = name.dropLast(digits.count)
        let next = String(n + 1)
        let padded = String(repeating: "0", count: max(0, digits.count - next.count)) + next
        return String(stem) + padded
    }

    private func fourCC(_ code: FourCharCode) -> String {
        let bytes = [24, 16, 8, 0].map { UInt8((code >> $0) & 0xFF) }
        return String(bytes: bytes, encoding: .ascii) ?? String(code)
    }
}

// MARK: - Frames and sound buffers (dataQueue)

extension CameraController: AVCaptureVideoDataOutputSampleBufferDelegate, AVCaptureAudioDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        if output === audioOutput {
            if let desc = CMSampleBufferGetFormatDescription(sampleBuffer),
               let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(desc) {
                lastAudioFormat = asbd.pointee
            }
            guard state == .recording, firstVideoPTS.isValid, CMTimeCompare(pts, firstVideoPTS) >= 0,
                  let input = audioInput, input.isReadyForMoreMediaData else { return }
            if input.append(sampleBuffer), !firstAudioPTS.isValid { firstAudioPTS = pts }
            return
        }
        guard output === videoOutput, let w = writer else { return }
        if state == .starting {
            guard w.startWriting() else {
                state = .idle
                publish {
                    $0.errorText = "Could not write the clip: \(w.error?.localizedDescription ?? "unknown")"
                    $0.isRecording = false
                    $0.endWatchRecording(reason: "the clip did not start")
                }
                return
            }
            w.startSession(atSourceTime: pts)
            firstVideoPTS = pts
            state = .recording
        }
        guard state == .recording, let input = videoInput else { return }
        if input.isReadyForMoreMediaData {
            if input.append(sampleBuffer) {
                lastVideoPTS = pts
                frameTimesUs.append(Int64((CMTimeGetSeconds(CMTimeSubtract(pts, firstVideoPTS)) * 1e6).rounded()))
            } else {
                droppedByWriter += 1
                drops.append(DroppedFrame(tS: CMTimeGetSeconds(CMTimeSubtract(pts, firstVideoPTS)),
                                          reason: "append failed: \(w.error?.localizedDescription ?? "?")",
                                          byWriter: true))
            }
        } else {
            droppedByWriter += 1
            drops.append(DroppedFrame(tS: CMTimeGetSeconds(CMTimeSubtract(pts, firstVideoPTS)),
                                      reason: "writer busy", byWriter: true))
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didDrop sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard output === videoOutput, state == .recording, firstVideoPTS.isValid else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        var reason = "unknown"
        if let r = CMGetAttachment(sampleBuffer, key: kCMSampleBufferAttachmentKey_DroppedFrameReason,
                                   attachmentModeOut: nil) {
            reason = String(describing: r)
        }
        droppedByCamera += 1
        drops.append(DroppedFrame(tS: CMTimeGetSeconds(CMTimeSubtract(pts, firstVideoPTS)), reason: reason,
                                  byWriter: false))
    }
}
