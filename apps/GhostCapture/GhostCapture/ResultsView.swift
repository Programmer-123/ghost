import SwiftUI

// The sheet that comes up after Stop when "Send to Mac after Stop" is on (RemoteFlow.swift runs it):
// the hit count, the upload, what the Mac measured, and the coach's cue.
//
// Every number on these screens is one the Mac sent. The phone prints it with the Mac's own label
// (MEASURED, PREDICTED or MOCK) and works nothing out, except for showing a launch speed in km/h.

/// Ghost's two colours: orange is what the player did, cyan is the ghost or the fix.
enum GhostColour {
    static let player = Color(red: 0xFF / 255, green: 0x8A / 255, blue: 0x3D / 255)
    static let fix = Color(red: 0x5B / 255, green: 0xE7 / 255, blue: 0xF0 / 255)
}

/// MEASURED, PREDICTED or MOCK, as the Mac labelled the numbers beside it.
struct LabelChip: View {
    let label: String

    var body: some View {
        Text(label.uppercased())
            .font(.caption2.bold())
            .foregroundStyle(.black)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(colour, in: Capsule())
    }

    private var colour: Color {
        switch label.uppercased() {
        case "MEASURED": return GhostColour.player
        case "PREDICTED": return GhostColour.fix
        case "MOCK": return Color.yellow
        default: return Color.gray
        }
    }
}

/// "Session    2026-12-05-data1": a name and what the Mac said for it.
struct FactLine: View {
    let name: String
    let value: String

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(name)
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.caption.monospacedDigit())
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

extension View {
    /// One panel of the results screen.
    func ghostCard() -> some View {
        self
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .topLeading)
            .background(Color.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 12))
    }
}

// MARK: - The sheet

struct RemoteSheet: View {
    @ObservedObject var flow: RemoteFlow

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                if flow.pressIgnored {
                    Text("Close this screen before you record.")
                        .font(.caption.bold())
                        .foregroundStyle(.yellow)
                        .padding(.top, 6)
                }
                content
            }
            .navigationTitle(title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button(closeTitle) {
                        closeTapped()
                    }
                }
            }
        }
        .interactiveDismissDisabled(true)
        .preferredColorScheme(.dark)
    }

    @ViewBuilder private var content: some View {
        switch flow.stage {
        case .idle:
            Color.clear
        case .asking:
            HitCountSheet(flow: flow)
        case .uploading:
            UploadingView(flow: flow)
        case .uploadFailed(let why):
            UploadFailedView(flow: flow, why: why)
        case .results:
            ResultsView(flow: flow)
        }
    }

    private var title: String {
        switch flow.stage {
        case .idle: return ""
        case .asking: return "Send to Mac"
        case .uploading: return "Sending"
        case .uploadFailed: return "Not sent"
        case .results: return "What the Mac measured"
        }
    }

    private var closeTitle: String {
        switch flow.stage {
        case .asking: return "Don't send"
        case .uploading: return "Cancel"
        case .results: return "Done"
        case .idle, .uploadFailed: return "Close"
        }
    }

    private func closeTapped() {
        if flow.stage == .uploading {
            flow.cancelUpload()
        } else {
            flow.close()
        }
    }
}

// MARK: - Sending

private struct UploadingView: View {
    @ObservedObject var flow: RemoteFlow

    var body: some View {
        VStack(spacing: 12) {
            if let fraction = flow.uploadFraction {
                ProgressView(value: fraction)
                    .frame(maxWidth: 420)
            } else {
                ProgressView()
            }
            Text(flow.uploadText)
                .font(.headline)
            Text(flow.clipName)
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(countText)
                .font(.caption)
                .foregroundStyle(.secondary)
            Button("Cancel") {
                flow.cancelUpload()
            }
            .buttonStyle(.bordered)
        }
        .padding()
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var countText: String {
        guard let count = flow.sentCount else { return "Sent without a hit count." }
        return count == 1 ? "You played 1 hit." : "You played \(count) hits."
    }
}

private struct UploadFailedView: View {
    @ObservedObject var flow: RemoteFlow
    let why: String
    @AppStorage(RemoteKeys.macAddress) private var macAddress = ""
    @AppStorage(RemoteKeys.uploadToken) private var uploadToken = ""

    var body: some View {
        Form {
            Section {
                Text(why)
                    .foregroundStyle(.red)
                Text("The clip and its sidecar are still on the phone. Share and the Finder still work.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            Section("Your Mac") {
                TextField("Address, for example 192.168.1.20:8000", text: $macAddress)
                    .keyboardType(.URL)
                    .autocorrectionDisabled()
                    .textInputAutocapitalization(.never)
                SecureField("Upload token", text: $uploadToken)
            }
            Section {
                Button("Try again") {
                    flow.retryUpload()
                }
                Button("Change the hit count") {
                    flow.askAgain()
                }
            }
        }
    }
}

// MARK: - What the Mac measured

private struct ResultsView: View {
    @ObservedObject var flow: RemoteFlow

    var body: some View {
        ScrollView {
            HStack(alignment: .top, spacing: 12) {
                ClipCard(flow: flow)
                CoachCard(flow: flow)
            }
            .padding(12)
        }
    }
}

private struct ClipCard: View {
    @ObservedObject var flow: RemoteFlow

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text("WHAT THE MAC MEASURED")
                    .font(.caption.bold())
                    .foregroundStyle(.secondary)
                Spacer(minLength: 0)
                if let label = flow.outcome?.reply.label, !label.isEmpty {
                    LabelChip(label: label)
                }
            }
            if let reply = flow.outcome?.reply {
                ClipFacts(reply: reply, clipName: flow.clipName, block: flow.block, sentCount: flow.sentCount)
                if flow.isTrial {
                    Text("Trial: the hit numbers are not shown on the phone.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                } else {
                    HitList(rows: reply.rows ?? [])
                }
            }
        }
        .ghostCard()
    }
}

private struct ClipFacts: View {
    let reply: CaptureReply
    let clipName: String
    let block: String
    let sentCount: Int?

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            FactLine(name: "Session", value: reply.session ?? "not said")
            FactLine(name: "Clip", value: reply.clip ?? clipName)
            if !block.isEmpty {
                FactLine(name: "Block", value: block)
            }
            Text(measuredText)
                .font(.title3.bold())
                .foregroundStyle(GhostColour.player)
            Text(playedText)
                .font(.subheadline)
                .fixedSize(horizontal: false, vertical: true)
            verdict
            if let timing = timingText {
                Text(timing)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    @ViewBuilder private var verdict: some View {
        if reply.complete == true {
            Label("Complete", systemImage: "checkmark.circle.fill")
                .font(.headline)
                .foregroundStyle(.green)
        } else {
            Label("Measured, not complete", systemImage: "exclamationmark.circle.fill")
                .font(.headline)
                .foregroundStyle(.yellow)
            if let reason = reply.reason, !reason.isEmpty {
                Text(reason)
                    .font(.subheadline)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var measuredText: String {
        guard let hits = reply.hits else { return "Hits measured: not said" }
        return hits == 1 ? "1 hit measured" : "\(hits) hits measured"
    }

    private var playedText: String {
        guard let played = reply.played ?? sentCount else {
            return "No hit count was given, so the Mac could not check its rows against one."
        }
        let said = played == 1 ? "You played 1" : "You played \(played)"
        guard let match = reply.rowsMatchPlayed else { return said + "." }
        return match ? said + ": the counts match." : said + ": the counts differ."
    }

    private var timingText: String? {
        guard let since = reply.sinceStopS else { return nil }
        let text = String(format: "Rows ready %.1f s after Stop", since)
        guard let target = reply.targetS else { return text + "." }
        return text + String(format: " (target: within %.0f s).", target)
    }
}

/// A few numbers per hit, as the Mac measured them.
private struct HitList: View {
    let rows: [HitRow]

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            ForEach(shown.indices, id: \.self) { i in
                HitLine(number: i + 1, row: shown[i])
            }
            if rows.count > shown.count {
                Text(moreText)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var shown: [HitRow] {
        Array(rows.prefix(40))
    }

    private var moreText: String {
        "and \(rows.count - shown.count) more, on the Mac"
    }
}

private struct HitLine: View {
    let number: Int
    let row: HitRow

    var body: some View {
        VStack(alignment: .leading, spacing: 1) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(name)
                    .bold()
                Text(numbers)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .font(.caption.monospacedDigit())
            .foregroundStyle(row.clean == false ? Color.secondary : Color.primary)
            if row.clean == false, let flags = row.flags, !flags.isEmpty {
                Text(flags)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var name: String {
        "#\(row.hitNo ?? number)"
    }

    /// The launch speed in km/h (the Mac's metres a second times 3.6), the height on the front wall, the miss.
    private var numbers: String {
        var pieces: [String] = []
        if let speed = row.speedLaunchMps {
            pieces.append(String(format: "%.0f km/h", speed * 3.6))
        } else {
            pieces.append("speed not measured")
        }
        if let height = row.wallYM {
            pieces.append(String(format: "wall %.2f m high", height))
        } else {
            pieces.append("wall point not measured")
        }
        if let miss = row.missM {
            pieces.append(String(format: "miss %.2f m", miss))
        }
        return pieces.joined(separator: " · ")
    }
}

// MARK: - The coach

/// The coach's side of the results screen. The rehearsal screen (RemoteSettings.swift) shows it too.
struct CoachCard: View {
    @ObservedObject var flow: RemoteFlow

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("THE COACH")
                .font(.caption.bold())
                .foregroundStyle(.secondary)
            switch flow.coach {
            case .notAsked(let why):
                CoachIdle(flow: flow, why: why)
            case .thinking(let since):
                CoachThinking(flow: flow, since: since)
            case .failed(let why):
                CoachFailed(flow: flow, why: why)
            case .done:
                if let reply = flow.coachReply {
                    CoachAnswer(flow: flow, reply: reply)
                }
            }
        }
        .ghostCard()
    }
}

private struct CoachIdle: View {
    @ObservedObject var flow: RemoteFlow
    let why: String

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if !why.isEmpty {
                Text(why)
                    .font(.subheadline)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if flow.coachBlocker == nil {
                Button("Ask the coach") {
                    flow.askCoach()
                }
                .buttonStyle(.borderedProminent)
            }
        }
    }
}

private struct CoachThinking: View {
    @ObservedObject var flow: RemoteFlow
    let since: Date

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                ProgressView()
                Text("The coach is thinking")
                    .font(.headline)
                Text(since, style: .timer)
                    .font(.headline.monospacedDigit())
            }
            Text("This usually takes 30 to 90 seconds. The Mac needs the internet for it.")
                .font(.footnote)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Button("Cancel") {
                flow.cancelCoach()
            }
            .buttonStyle(.bordered)
        }
    }
}

private struct CoachFailed: View {
    @ObservedObject var flow: RemoteFlow
    let why: String

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("No cue")
                .font(.headline)
            Text(why)
                .font(.subheadline)
                .foregroundStyle(.red)
                .fixedSize(horizontal: false, vertical: true)
            Button("Try again") {
                flow.askCoach()
            }
            .buttonStyle(.borderedProminent)
        }
    }
}

/// What the coach answered: the cue as a caption, its voice, the fix with its PREDICTED numbers, the ghost.
private struct CoachAnswer: View {
    @ObservedObject var flow: RemoteFlow
    let reply: CoachReply
    @Environment(\.openURL) private var openURL

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if isMock {
                HStack(spacing: 6) {
                    LabelChip(label: "MOCK")
                    Text("Made-up hits, not your swing.")
                        .font(.caption)
                }
            }
            cueBlock
            voiceRow
            if let fix = reply.fix {
                FixBlock(fix: fix, prediction: reply.prediction)
            }
            extras
            ghostRow
        }
    }

    private var isMock: Bool {
        reply.rehearsal == true || (reply.label ?? "").uppercased() == "MOCK"
    }

    @ViewBuilder private var cueBlock: some View {
        if let cue = reply.cue, !cue.isEmpty {
            Text("CUE")
                .font(.caption2.bold())
                .foregroundStyle(.secondary)
            Text(cue)
                .font(.title2.bold())
                .foregroundStyle(GhostColour.fix)
                .fixedSize(horizontal: false, vertical: true)
            if let message = reply.message, !message.isEmpty {
                Text(message)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        } else {
            Text(reply.message ?? "The coach named no fix this turn.")
                .font(.headline)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    @ViewBuilder private var voiceRow: some View {
        if flow.voice != .silent {
            HStack(spacing: 8) {
                Button {
                    flow.stopSpeaking()
                } label: {
                    Label("Stop", systemImage: "stop.fill")
                }
                .buttonStyle(.bordered)
                Text(flow.voice == .coach ? "The coach's voice" : "The phone's own voice, not the coach's")
                    .font(.caption)
            }
        } else if flow.canSpeak {
            if flow.hasCoachVoice {
                Button {
                    flow.replayCue()
                } label: {
                    Label("Play the cue", systemImage: "speaker.wave.2.fill")
                }
                .buttonStyle(.bordered)
            } else {
                Button {
                    flow.readCueAloud()
                } label: {
                    Label("Read it out in the phone's own voice (not the coach's)", systemImage: "speaker.wave.2")
                }
                .buttonStyle(.bordered)
            }
        }
        if let note = flow.cueNote, !note.isEmpty {
            Text(note)
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        if let problem = flow.micProblem {
            Text(problem)
                .font(.caption.bold())
                .foregroundStyle(.red)
                .fixedSize(horizontal: false, vertical: true)
        } else if let note = flow.micNote {
            Text(note)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    @ViewBuilder private var extras: some View {
        if let basis = reply.basis, !basis.isEmpty {
            FactLine(name: "Fix finder", value: basis)
        }
        if let text = reply.text, !text.isEmpty {
            Text("THE COACH SAYS")
                .font(.caption2.bold())
                .foregroundStyle(.secondary)
            Text(text)
                .font(.footnote)
                .fixedSize(horizontal: false, vertical: true)
        }
        if let note = reply.note, !note.isEmpty {
            Text(note)
                .font(.footnote)
                .foregroundStyle(.yellow)
                .fixedSize(horizontal: false, vertical: true)
        }
        if let seconds = reply.seconds {
            Text(String(format: "The coach took %.0f s.", seconds))
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
    }

    @ViewBuilder private var ghostRow: some View {
        if let url = flow.ghostURL {
            Button {
                flow.stopSpeaking()
                openURL(url)
            } label: {
                Label("Open the ghost", systemImage: "safari")
            }
            .buttonStyle(.bordered)
            Text(ghostWords(url))
                .font(.caption2)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func ghostWords(_ url: URL) -> String {
        guard let note = reply.ghostNote, !note.isEmpty else { return url.absoluteString }
        return url.absoluteString + " opens " + note
    }
}

/// The fix the coach logged a prediction for, with the numbers its tools computed. Each number keeps the
/// label the Mac gave it, so the miss before says MEASURED (or MOCK) inside a PREDICTED fix.
private struct FixBlock: View {
    let fix: CoachFix
    let prediction: CoachPrediction?

    private struct Fact {
        let name: String
        let value: String
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text("THE FIX")
                    .font(.caption2.bold())
                    .foregroundStyle(.secondary)
                LabelChip(label: prediction?.label ?? "PREDICTED")
            }
            Text(fixLine)
                .font(.headline)
                .foregroundStyle(GhostColour.fix)
                .fixedSize(horizontal: false, vertical: true)
            if let caption = fix.caption, !caption.isEmpty {
                Text(caption)
                    .font(.subheadline)
                    .fixedSize(horizontal: false, vertical: true)
            }
            ForEach(facts.indices, id: \.self) { i in
                FactLine(name: facts[i].name, value: facts[i].value)
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .overlay {
            RoundedRectangle(cornerRadius: 8)
                .stroke(GhostColour.fix.opacity(0.6), lineWidth: 1)
        }
    }

    private var fixLine: String {
        let name = fix.name ?? fix.id ?? "a fix"
        guard let size = fix.size?.text else { return name }
        return name + ": " + size
    }

    private var facts: [Fact] {
        var out: [Fact] = []
        guard let p = prediction else { return out }
        if let gain = quoted(p.gain?.middle) {
            out.append(Fact(name: "Predicted gain", value: gain))
        }
        if let range = p.gain?.text {
            out.append(Fact(name: "Its range", value: range))
        }
        if let range = p.retestRange?.text {
            out.append(Fact(name: "The retest should measure", value: range))
        }
        if let before = plain(p.missBefore) {
            out.append(Fact(name: "Miss before", value: before))
        }
        if let after = plain(p.missAfter) {
            out.append(Fact(name: "Miss after", value: after))
        }
        if let noise = plain(p.detectable) {
            out.append(Fact(name: "The retest can tell from noise", value: noise))
        }
        if let used = p.hitsUsed {
            out.append(Fact(name: "Hits used", value: String(used)))
        }
        if let basis = p.basis, !basis.isEmpty {
            out.append(Fact(name: "Predicted by", value: basis))
        }
        return out
    }

    /// "84 cm closer (PREDICTED)": the number as it is quoted, then the Mac's label for it.
    private func quoted(_ quantity: Quantity?) -> String? {
        guard let quantity, let text = quantity.text else { return nil }
        return withLabel(text, quantity.label)
    }

    /// "1.92 m (MEASURED)": the number as sent, then the Mac's label for it.
    private func plain(_ quantity: Quantity?) -> String? {
        guard let quantity, let text = quantity.amount else { return nil }
        return withLabel(text, quantity.label)
    }

    private func withLabel(_ text: String, _ label: String?) -> String {
        guard let label, !label.isEmpty else { return text }
        return text + " (" + label + ")"
    }
}
