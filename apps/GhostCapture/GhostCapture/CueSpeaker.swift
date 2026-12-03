import AVFoundation
import UIKit

/// Speaks the coach's cue, and gives the microphone back afterwards.
///
/// The camera keeps the phone's audio session in record / measurement mode (CameraController), and iOS plays
/// nothing in that category. So for the few seconds of a cue this class borrows the session: it notes how the
/// camera set it (once, before the first cue), switches to play-and-record through the speaker, plays, then
/// puts the camera's settings back with the same calls CameraController makes, and checks that every one of
/// them is back. If one is not, `micProblem` says so in plain words and the screen shows it in red.
///
/// It never runs during a recording: RemoteFlow asks first, and a record press stops the cue and returns the
/// session before the recording starts (RemoteFlow.recordPressed). With "Speak the cue" off, and on trial
/// blocks, nothing here ever runs, and the audio session is never touched.
///
/// Two voices, never mixed up on screen: `.coach` is the Mac's mp3 (ElevenLabs saying exactly the cue), and
/// `.phone` is the phone's own built-in speech, offered only when no mp3 came.
@MainActor
final class CueSpeaker {
    enum Voice: Equatable {
        case silent
        case coach
        case phone
    }

    /// How long the microphone is left to settle after a cue before a recording may start.
    static let settleSeconds = 0.5
    /// No cue may hold the audio session for longer than this.
    static let longestCueSeconds = 30.0

    /// The audio session settings the camera chose (CameraController.configureAudioSession).
    private struct Snapshot {
        let category: AVAudioSession.Category
        let mode: AVAudioSession.Mode
        let options: AVAudioSession.CategoryOptions
        let sampleRate: Double
        let input: String?
        let dataSource: String?
        let polarPattern: String?

        init(_ s: AVAudioSession) {
            category = s.category
            mode = s.mode
            options = s.categoryOptions
            sampleRate = s.sampleRate
            let port = s.currentRoute.inputs.first
            input = port?.portType.rawValue
            dataSource = port?.selectedDataSource?.dataSourceName
            polarPattern = port?.selectedDataSource?.selectedPolarPattern?.rawValue
        }

        /// What differs from the camera's settings, in plain words. Empty when nothing does.
        func differences(from camera: Snapshot) -> [String] {
            var out: [String] = []
            if category != camera.category {
                out.append("category \(category.rawValue)")
            }
            if mode != camera.mode {
                out.append("mode \(mode.rawValue)")
            }
            if options != camera.options {
                out.append("options changed")
            }
            if abs(sampleRate - camera.sampleRate) > 0.5 {
                out.append("\(Int(sampleRate)) Hz")
            }
            if input != camera.input {
                out.append("input \(input ?? "none")")
            }
            if dataSource != camera.dataSource {
                out.append("\(dataSource ?? "no") microphone")
            }
            if polarPattern != camera.polarPattern {
                out.append("pattern \(polarPattern ?? "none")")
            }
            return out
        }
    }

    /// Who is speaking now.
    private(set) var voice: Voice = .silent
    /// After a cue: the microphone is back as the camera set it (checked), or is being checked.
    private(set) var micNote: String?
    /// After a cue: it is not. Shown in red until a later check passes.
    private(set) var micProblem: String?
    /// Why the last cue could not be spoken.
    private(set) var lastError: String?
    /// Called on the main thread whenever any of the above changes.
    var onChange: (@MainActor () -> Void)?

    private var player: AVAudioPlayer?
    private var synthesizer: AVSpeechSynthesizer?
    private var reference: Snapshot?  // how the camera set the session, noted once before the first cue
    private var holding = false  // a cue has the session now
    private var returnedAt: Date?
    private var minder: Task<Void, Never>?
    private var recheck: Task<Void, Never>?
    private var appObserver: NSObjectProtocol?

    /// True while a cue has the audio session, so the microphone is not as the camera set it.
    var isHolding: Bool {
        holding
    }

    // MARK: - Speaking

    /// Plays the coach's own voice: the Mac's mp3 of exactly the cue. False, with lastError set, when it can't.
    @discardableResult
    func play(mp3 data: Data) -> Bool {
        silence()
        lastError = nil
        guard borrowSession() else {
            onChange?()
            return false
        }
        do {
            let p = try AVAudioPlayer(data: data, fileTypeHint: AVFileType.mp3.rawValue)
            p.prepareToPlay()
            guard p.play() else {
                throw NSError(domain: "GhostCapture", code: 3,
                              userInfo: [NSLocalizedDescriptionKey: "the phone would not start playing it"])
            }
            player = p
            voice = .coach
            mind(grace: 0)
            onChange?()
            return true
        } catch {
            lastError = "The cue could not be played: \(error.localizedDescription)"
            returnSession()
            onChange?()
            return false
        }
    }

    /// Reads text aloud with the phone's own built-in speech. This is never the coach's voice.
    @discardableResult
    func say(_ text: String) -> Bool {
        silence()
        lastError = nil
        guard borrowSession() else {
            onChange?()
            return false
        }
        let s = AVSpeechSynthesizer()
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = AVSpeechSynthesisVoice(language: "en-GB")
        s.speak(utterance)
        synthesizer = s
        voice = .phone
        mind(grace: 1.0)
        onChange?()
        return true
    }

    /// Stops whatever is speaking and gives the audio session back to the camera, now.
    func stop() {
        let wasBusy = voice != .silent || holding
        silence()
        returnSession()
        if wasBusy {
            onChange?()
        }
    }

    /// For a record press: stops a cue, gives the session back, and says how many seconds to wait before the
    /// recording starts so the microphone has settled. 0 when no cue ended in the last half second.
    func settleTime() -> Double {
        stop()
        guard let returnedAt else { return 0 }
        return max(0, CueSpeaker.settleSeconds - Date().timeIntervalSince(returnedAt))
    }

    /// Stops the sound but keeps the session, so one cue can follow another without switching twice.
    private func silence() {
        minder?.cancel()
        minder = nil
        if let p = player {
            p.stop()
            player = nil
        }
        if let s = synthesizer {
            _ = s.stopSpeaking(at: .immediate)
            synthesizer = nil
        }
        voice = .silent
    }

    private var isSounding: Bool {
        if let p = player {
            return p.isPlaying
        }
        if let s = synthesizer {
            return s.isSpeaking
        }
        return false
    }

    // MARK: - The audio session

    /// Notes the camera's settings (the first time) and switches the session so the speaker can play.
    private func borrowSession() -> Bool {
        if holding {
            return true
        }
        watchApp()
        recheck?.cancel()
        recheck = nil
        let s = AVAudioSession.sharedInstance()
        if reference == nil {
            reference = Snapshot(s)
        }
        holding = true
        do {
            try s.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker])
            try s.setActive(true)
            return true
        } catch {
            lastError = "The phone's sound could not be switched to play the cue: \(error.localizedDescription)"
            returnSession()
            return false
        }
    }

    /// Puts the camera's settings back and checks them. Does nothing when no cue has the session.
    private func returnSession() {
        guard holding, let camera = reference else { return }
        holding = false
        let s = AVAudioSession.sharedInstance()
        var failure: String?
        do {
            try s.setCategory(camera.category, mode: camera.mode, options: camera.options)
            if camera.category == .record {
                // The same calls, in the same order, as CameraController.configureAudioSession().
                try s.setPreferredSampleRate(48_000)
                if let mic = s.availableInputs?.first(where: { $0.portType == .builtInMic }) {
                    try s.setPreferredInput(mic)
                    if let back = mic.dataSources?.first(where: { $0.orientation == .back }) {
                        if back.supportedPolarPatterns?.contains(.omnidirectional) == true {
                            try back.setPreferredPolarPattern(.omnidirectional)
                        }
                        try mic.setPreferredDataSource(back)
                    }
                }
            }
            try s.setActive(true)
        } catch {
            failure = error.localizedDescription
        }
        returnedAt = Date()
        let problem = failure
        check(against: camera, failure: problem, settled: false)
        // The route can take a moment to settle, so the verdict is the second look, a second later.
        recheck?.cancel()
        recheck = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 1_000_000_000)
            guard let self, !Task.isCancelled, !self.holding else { return }
            self.check(against: camera, failure: problem, settled: true)
            self.onChange?()
        }
    }

    private func check(against camera: Snapshot, failure: String?, settled: Bool) {
        var wrong = Snapshot(AVAudioSession.sharedInstance()).differences(from: camera)
        if let failure {
            wrong.append(failure)
        }
        if wrong.isEmpty {
            micProblem = nil
            micNote = "Microphone checked after the spoken cue: back as the camera set it."
        } else if settled {
            micNote = nil
            micProblem = "After a spoken cue the microphone is not as the camera set it ("
                + wrong.joined(separator: ", ")
                + "). Close GhostCapture and open it again before you record."
        } else {
            micNote = "Checking the microphone after the spoken cue…"
        }
    }

    // MARK: - When a cue ends

    /// Watches the cue and gives the microphone back as soon as it ends, or after longestCueSeconds whatever
    /// happens (a phone call can cut a cue short without telling the app). `grace` is how long a voice may
    /// take to start before silence counts as the end.
    private func mind(grace: Double) {
        minder?.cancel()
        minder = Task { @MainActor [weak self] in
            var waited = 0.0
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 200_000_000)
                waited += 0.2
                guard let self, !Task.isCancelled else { return }
                if waited > CueSpeaker.longestCueSeconds || (waited >= grace && !self.isSounding) {
                    self.stop()
                    return
                }
            }
        }
    }

    /// A cue stops when the app leaves the screen (Safari for the ghost page, Control Centre, a call), so the
    /// microphone is back as the camera set it before the app can be suspended.
    private func watchApp() {
        guard appObserver == nil else { return }
        appObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.willResignActiveNotification, object: nil, queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.stop()
            }
        }
    }
}
