import Foundation
import SwiftUI

/// Where the phone-as-remote settings are kept: UserDefaults, the store @AppStorage uses.
enum RemoteKeys {
    static let macAddress = "macAddress"  // typed in Upload to Mac (ContentView)
    static let uploadToken = "uploadToken"  // typed in Upload to Mac (ContentView)
    static let sendAfterStop = "sendAfterStop"  // "Send to Mac after Stop"
    static let coachAfterSend = "coachAfterSend"  // "Ask the coach after sending"
    static let speakCue = "speakCue"  // "Speak the cue"
    static let lastCount = "lastHitCount"  // the last answer to "How many hits did you play?"
    static let firstCount = 5
    static let maxCount = 500  // the Mac takes 1 to 500

    /// A switch that is on until the player turns it off.
    static func isOn(_ key: String) -> Bool {
        (UserDefaults.standard.object(forKey: key) as? Bool) ?? true
    }
}

/// The phone as the remote. With "Send to Mac after Stop" on, this runs what happens after Stop: ask how many
/// hits were played, send the sidecar and the clip, show what the Mac measured, ask the coach, then show its
/// cue and speak it. One clip at a time, on one sheet (ResultsView.swift).
///
/// The phone measures nothing and works nothing out: every number on its screens is one the Mac sent.
///
/// Trials: a block named T and two digits (T07), or a session with "trial" in its name, is only sent. The phone shows no
/// hit numbers for it, never asks the coach about it and never speaks, because the blind trial routine on the
/// Mac coaches trials (the Mac's /remote/coach refuses them too).
@MainActor
final class RemoteFlow: ObservableObject {
    enum Stage: Equatable {
        case idle
        case asking  // "How many hits did you play?"
        case uploading
        case uploadFailed(String)
        case results
    }

    enum Coach: Equatable {
        case notAsked(String)  // why not, in plain words ("" when there is nothing to say)
        case thinking(Date)  // since when
        case failed(String)
        case done
    }

    private struct PendingClip {
        let clip: URL
        let sidecar: URL
    }

    // ---- what the screens show ----
    /// The sheet is up. ContentView binds its sheet to this.
    @Published var showing = false
    @Published private(set) var count = RemoteKeys.firstCount
    @Published private(set) var stage: Stage = .idle
    @Published private(set) var coach: Coach = .notAsked("")
    @Published private(set) var clipName = ""
    @Published private(set) var block = ""
    @Published private(set) var uploadText = ""
    @Published private(set) var uploadFraction: Double?
    @Published private(set) var outcome: ClipOutcome?
    @Published private(set) var sentCount: Int?
    @Published private(set) var coachReply: CoachReply?
    @Published private(set) var rehearsing = false
    @Published private(set) var voice: CueSpeaker.Voice = .silent
    @Published private(set) var cueNote: String?
    @Published private(set) var micNote: String?
    @Published private(set) var micProblem: String?
    @Published private(set) var pressIgnored = false
    @Published private(set) var startPending = false

    private let speaker: CueSpeaker
    private weak var camera: CameraController?
    private var current: PendingClip?
    private var uploadTask: Task<Void, Never>?
    private var coachTask: Task<Void, Never>?
    private var cueAudio: Data?
    private var mostSent: Int64 = 0  // the furthest the upload's progress has been, so a late report can't undo it

    init() {
        speaker = CueSpeaker()
        speaker.onChange = { [weak self] in
            self?.speakerChanged()
        }
    }

    /// ContentView hands over the camera once, so a cue is never spoken while it records.
    func attach(_ camera: CameraController) {
        self.camera = camera
    }

    // MARK: - After Stop

    /// A clip and its sidecar were just saved, and "Send to Mac after Stop" is on.
    /// A clip that lands while the sheet is up, or while the next clip is already being filmed, is left for
    /// the Upload to Mac button and Share.
    func clipFinished(clip: URL, sidecar: URL) {
        if showing || camera?.isRecording == true {
            return
        }
        stopSpeaking()
        coachTask?.cancel()
        coachTask = nil
        current = PendingClip(clip: clip, sidecar: sidecar)
        clipName = clip.lastPathComponent
        block = RemoteFlow.blockName(ofClip: clip)
        outcome = nil
        sentCount = nil
        coachReply = nil
        cueAudio = nil
        cueNote = nil
        rehearsing = false
        uploadText = ""
        uploadFraction = nil
        pressIgnored = false
        coach = .notAsked("")
        let last = UserDefaults.standard.integer(forKey: RemoteKeys.lastCount)
        count = last >= 1 ? min(last, RemoteKeys.maxCount) : RemoteKeys.firstCount
        stage = .asking
        showing = true
    }

    /// The + and - buttons on the count sheet.
    func changeCount(by step: Int) {
        count = min(max(count + step, 1), RemoteKeys.maxCount)
    }

    /// Sends the sidecar, then the clip. `played` is the count on the sheet, or nil for "Send without a count".
    func send(played: Int?) {
        guard let item = current, uploadTask == nil else { return }
        if let played {
            UserDefaults.standard.set(played, forKey: RemoteKeys.lastCount)
        }
        sentCount = played
        stage = .uploading
        uploadText = "Sending the sidecar…"
        uploadFraction = nil
        mostSent = 0
        let address = RemoteFlow.address
        let token = RemoteFlow.token
        let progress: @Sendable (Int64, Int64) -> Void = { [weak self] sent, total in
            Task { @MainActor [weak self] in
                self?.uploadProgress(sent: sent, total: total)
            }
        }
        uploadTask = Task { @MainActor [weak self] in
            do {
                let result = try await RemoteClient.sendClip(clip: item.clip, sidecar: item.sidecar,
                                                             address: address, token: token, played: played,
                                                             progress: progress)
                guard let self, !Task.isCancelled else { return }
                self.uploadTask = nil
                self.uploaded(result)
            } catch {
                guard let self, !Task.isCancelled else { return }
                self.uploadTask = nil
                self.stage = .uploadFailed(self.words(for: error, address: address))
            }
        }
    }

    /// Cancel while the clip is on its way.
    func cancelUpload() {
        uploadTask?.cancel()
        uploadTask = nil
        stage = .uploadFailed("Sending was cancelled. If the Mac already had the whole clip, it keeps it and "
                              + "measures it, and it will refuse the same clip a second time.")
    }

    /// Try again, with the same count.
    func retryUpload() {
        send(played: sentCount)
    }

    /// Back to "How many hits did you play?".
    func askAgain() {
        guard uploadTask == nil, current != nil else { return }
        stage = .asking
    }

    private func uploadProgress(sent: Int64, total: Int64) {
        guard stage == .uploading, sent >= mostSent else { return }
        mostSent = sent
        if total <= 0 || sent <= 0 {
            // Nothing counted yet (or iOS reports no progress for this upload): a spinner, not an empty bar.
            uploadFraction = nil
            uploadText = "Sending the clip…"
        } else if sent < total {
            uploadFraction = Double(sent) / Double(total)
            let done = ByteCountFormatter.string(fromByteCount: sent, countStyle: .file)
            let all = ByteCountFormatter.string(fromByteCount: total, countStyle: .file)
            uploadText = "Sending the clip: \(done) of \(all)"
        } else {
            uploadFraction = nil
            uploadText = "The Mac has the clip and is measuring it…"
        }
    }

    private func uploaded(_ result: ClipOutcome) {
        outcome = result
        uploadText = ""
        uploadFraction = nil
        if let name = result.reply.block, !name.isEmpty {
            block = name
        }
        stage = .results
        if let why = coachBlocker {
            coach = .notAsked(why)
        } else if RemoteKeys.isOn(RemoteKeys.coachAfterSend) {
            askCoach()
        } else {
            coach = .notAsked("\"Ask the coach after sending\" is off.")
        }
    }

    // MARK: - The coach

    /// Why the coach cannot be asked about this clip, in plain words, or nil when it can.
    var coachBlocker: String? {
        if rehearsing {
            return nil
        }
        guard let reply = outcome?.reply else {
            return "No clip has been sent yet."
        }
        if isTrial {
            return "This is a trial, so the phone does not ask the coach. The trial routine on the Mac coaches trials."
        }
        guard let session = reply.session, !session.isEmpty else {
            return "The Mac did not say which session this clip is in, so the coach cannot be asked."
        }
        if reply.hitIds.isEmpty {
            if let hits = reply.hits, hits == 0 {
                return "The Mac found no hits in this clip, so there is nothing to coach."
            }
            if let why = reply.table?.why, !why.isEmpty {
                return "The Mac did not put this clip's hits in its hit table (\(why)), so the coach cannot read them."
            }
            return "The Mac did not put this clip's hits in its hit table, so the coach cannot read them."
        }
        return nil
    }

    /// Asks the Mac's coach about this clip's hits (or, in a rehearsal, about its MOCK hits). 30 to 90 s.
    func askCoach() {
        guard coachTask == nil else { return }
        let ask: CoachAsk
        if rehearsing {
            ask = .rehearsal
        } else {
            guard coachBlocker == nil, let reply = outcome?.reply, let session = reply.session else { return }
            ask = .hits(session: session, ids: reply.hitIds)
        }
        stopSpeaking()
        coachReply = nil
        cueAudio = nil
        cueNote = nil
        coach = .thinking(Date())
        let address = RemoteFlow.address
        let token = RemoteFlow.token
        let wantVoice = RemoteKeys.isOn(RemoteKeys.speakCue)
        coachTask = Task { @MainActor [weak self] in
            do {
                let reply = try await RemoteClient.coach(ask, address: address, token: token, voice: wantVoice)
                guard let self, !Task.isCancelled else { return }
                self.coachTask = nil
                self.coached(reply)
            } catch {
                guard let self, !Task.isCancelled else { return }
                self.coachTask = nil
                self.coach = .failed(self.words(for: error, address: address))
            }
        }
    }

    /// Cancel while the coach is thinking. The Mac stops the turn when the phone hangs up.
    func cancelCoach() {
        guard coachTask != nil else { return }
        coachTask?.cancel()
        coachTask = nil
        coach = .notAsked("You cancelled, so the coach was not asked to finish.")
    }

    private func coached(_ reply: CoachReply) {
        coachReply = reply
        cueAudio = reply.audioData
        coach = .done
        speakCue()
    }

    // MARK: - The cue's voice

    /// True when the cue may be spoken at all: there is one, and "Speak the cue" is on.
    var canSpeak: Bool {
        guard let cue = coachReply?.cue, !cue.isEmpty else { return false }
        return RemoteKeys.isOn(RemoteKeys.speakCue)
    }

    /// True when the Mac sent the coach's own voice for this cue.
    var hasCoachVoice: Bool {
        cueAudio != nil
    }

    /// "Play the cue": the coach's voice again.
    func replayCue() {
        speakCue()
    }

    /// The phone's own built-in voice reads the cue. Only ever on a tap, and never called the coach's voice.
    func readCueAloud() {
        guard canSpeak, let cue = coachReply?.cue else { return }
        if let why = quietReason {
            cueNote = why
            return
        }
        if speaker.say(cue) {
            cueNote = "That is the phone's own voice, not the coach's."
        } else {
            cueNote = speaker.lastError ?? "The phone could not read the cue out."
        }
    }

    func stopSpeaking() {
        speaker.stop()
    }

    /// Why the phone must not make a sound now, or nil when it may. A cue borrows the microphone's audio
    /// session, so it is never spoken while the camera records or before the camera has set that session up.
    private var quietReason: String? {
        guard let camera = camera, camera.isReady else {
            return "The camera is not ready, so the cue is shown, not spoken."
        }
        if camera.isRecording {
            return "The phone is recording, so the cue is shown, not spoken. Stop first, then tap Play the cue."
        }
        return nil
    }

    /// Speaks the cue in the coach's voice, when that is allowed and the Mac sent one.
    private func speakCue() {
        guard let reply = coachReply, let cue = reply.cue, !cue.isEmpty else { return }
        guard RemoteKeys.isOn(RemoteKeys.speakCue) else {
            cueNote = "\"Speak the cue\" is off, so the cue is shown, not spoken."
            return
        }
        if let why = quietReason {
            cueNote = why
            return
        }
        guard let audio = cueAudio else {
            if let why = reply.audioNote, !why.isEmpty {
                cueNote = "The Mac sent no voice for this cue (\(why)), so it is shown, not spoken."
            } else {
                cueNote = "The Mac sent no voice for this cue, so it is shown, not spoken."
            }
            return
        }
        if speaker.play(mp3: audio) {
            cueNote = nil
        } else {
            cueNote = speaker.lastError ?? "The cue could not be played."
        }
    }

    private func speakerChanged() {
        voice = speaker.voice
        micNote = speaker.micNote
        micProblem = speaker.micProblem
    }

    // MARK: - The record button

    /// The record button or a volume button was pressed. Stopping is never delayed. Starting waits for a cue
    /// to stop and for the microphone to be back as the camera set it, and is refused while the sheet is up,
    /// so no clip is ever filmed behind it.
    func recordPressed(_ camera: CameraController) {
        self.camera = camera
        if camera.isRecording {
            camera.toggleRecording()
            return
        }
        if showing {
            pressIgnored = true
            return
        }
        if startPending {
            return
        }
        let wait = speaker.settleTime()
        if wait <= 0 {
            camera.toggleRecording()
            return
        }
        startPending = true
        let nanoseconds = UInt64(wait * 1_000_000_000)
        Task { @MainActor [weak self, weak camera] in
            try? await Task.sleep(nanoseconds: nanoseconds)
            guard let self else { return }
            self.startPending = false
            guard let camera, !camera.isRecording, !self.showing else { return }
            camera.startRecording()
        }
    }

    // MARK: - Rehearsal

    /// Asks the coach about the Mac's MOCK hits. It tests the Mac, the coach, its voice and the phone's sound
    /// at home, with no clip and no ball. Everything it shows is labelled MOCK.
    func rehearse() {
        guard coachTask == nil, !showing else { return }
        rehearsing = true
        outcome = nil
        askCoach()
    }

    func endRehearsal() {
        guard rehearsing else { return }
        coachTask?.cancel()
        coachTask = nil
        stopSpeaking()
        rehearsing = false
        coachReply = nil
        cueAudio = nil
        cueNote = nil
        coach = .notAsked("")
    }

    // MARK: - Closing

    /// Done, Close or Don't send on the sheet. Stops whatever is on its way.
    func close() {
        uploadTask?.cancel()
        uploadTask = nil
        coachTask?.cancel()
        coachTask = nil
        stopSpeaking()
        showing = false
    }

    /// The sheet has gone.
    func sheetClosed() {
        uploadTask?.cancel()
        uploadTask = nil
        coachTask?.cancel()
        coachTask = nil
        stopSpeaking()
        current = nil
        outcome = nil
        coachReply = nil
        cueAudio = nil
        cueNote = nil
        pressIgnored = false
        coach = .notAsked("")
        stage = .idle
    }

    // MARK: - Small things

    /// True for a trial: a block named T and two digits (T07), or a session with "trial" in its name.
    var isTrial: Bool {
        if RemoteFlow.isTrialBlock(block) {
            return true
        }
        if let session = outcome?.reply.session, session.lowercased().contains("trial") {
            return true
        }
        return false
    }

    static func isTrialBlock(_ name: String) -> Bool {
        let s = name.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        guard s.count == 3, s.hasPrefix("T") else { return false }
        return s.dropFirst().allSatisfy { $0.isASCII && $0.isNumber }
    }

    /// The block in a clip's name: GC_<time>_<block>.mov. "" when the name is not GhostCapture's.
    static func blockName(ofClip clip: URL) -> String {
        let stem = clip.deletingPathExtension().lastPathComponent
        let parts = stem.split(separator: "_", maxSplits: 2, omittingEmptySubsequences: false)
        guard parts.count == 3, String(parts[0]) == "GC" else { return "" }
        return String(parts[2])
    }

    /// The Mac's web page for this turn (the path the coach route returned), on port 3000 of the same Mac.
    var ghostURL: URL? {
        RemoteClient.webURL(address: RemoteFlow.address, path: coachReply?.ghostPath)
    }

    private static var address: String {
        UserDefaults.standard.string(forKey: RemoteKeys.macAddress) ?? ""
    }

    private static var token: String {
        UserDefaults.standard.string(forKey: RemoteKeys.uploadToken) ?? ""
    }

    private func words(for error: Error, address: String) -> String {
        if let known = error as? RemoteError {
            return known.message
        }
        if error is URLError {
            let mac = address.isEmpty ? "the Mac" : "the Mac at \(address)"
            return "Could not reach \(mac): \(error.localizedDescription) Check the address, that the Mac is on "
                + "the same network as the phone (on court, the phone's hotspot), and that its service was "
                + "started with --host 0.0.0.0."
        }
        return error.localizedDescription
    }
}
