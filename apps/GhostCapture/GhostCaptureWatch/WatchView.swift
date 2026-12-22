import SwiftUI

struct WatchView: View {
    @EnvironmentObject private var rec: WatchRecorder

    private let cyan = Color(red: 0x5B / 255, green: 0xE7 / 255, blue: 0xF0 / 255)
    private let orange = Color(red: 0xFF / 255, green: 0x8A / 255, blue: 0x3D / 255)

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                Text(title).font(.headline).foregroundStyle(titleColor)
                if rec.phase == .recording {
                    Text(String(format: "%@  %d:%02d", rec.block, Int(rec.elapsed) / 60, Int(rec.elapsed) % 60))
                        .font(.body.monospacedDigit())
                    Text(String(format: "%d samples, %.0f Hz", rec.samples, rec.rateHz))
                        .font(.caption2.monospacedDigit())
                    if !rec.buzzStatus.isEmpty {
                        Text(rec.buzzStatus).font(.caption2).foregroundStyle(orange)
                    }
                }
                Text(rec.phoneReachable ? "Phone connected" : "Phone not connected")
                    .font(.caption2)
                    .foregroundStyle(rec.phoneReachable ? .green : .yellow)
                armButton
                recordButton
                if rec.unsentCount > 0 {
                    Button("Send \(rec.unsentCount) again") { rec.resendUnsent() }
                        .font(.caption)
                }
                Text(rec.message)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                Text("Wrist down: \(rec.keeperName)")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                if rec.phase == .idle || rec.phase == .armed { buzzControls }
            }
        }
    }

    /// The buzz test (services/buzz): off unless switched on here.
    @ViewBuilder private var buzzControls: some View {
        Toggle("Buzz test", isOn: $rec.buzzOn)
            .font(.caption)
            .tint(orange)
            .accessibilityHint("Buzzes at random on some swings and logs which")
        if rec.buzzOn {
            Text("On: random buzzes in every block").font(.caption2).foregroundStyle(orange)
            Button("Buzz type: \(rec.buzzHaptic)") { rec.nextBuzzHaptic() }
                .font(.caption2)
            Button("Buzz check, arm still") { rec.startBuzzCheck() }
                .font(.caption2)
                .accessibilityHint("Half a minute of buzzes with your arm still on a table")
        }
    }

    private var title: String {
        switch rec.phase {
        case .idle: return "Ghost watch"
        case .arming: return "Arming…"
        case .armed: return "Armed"
        case .recording: return "Recording"
        case .saving: return "Saving…"
        }
    }

    private var titleColor: Color {
        switch rec.phase {
        case .recording: return .red
        case .armed: return cyan
        default: return .primary
        }
    }

    @ViewBuilder private var armButton: some View {
        if rec.phase == .idle {
            Button("Arm") { rec.arm() }
                .tint(cyan)
                .accessibilityHint("Keeps recording with your wrist down for the whole session")
        } else if rec.phase == .armed {
            Button("Disarm") { rec.disarm() }
        }
    }

    @ViewBuilder private var recordButton: some View {
        if rec.phase == .recording {
            Button("Stop") { rec.stop(by: "watch button") }
                .tint(.red)
        } else if rec.phase == .idle || rec.phase == .armed {
            Button("Record here") { rec.startHere() }
                .font(.caption)
                .accessibilityHint("Records without the phone; the claps line it up later")
        }
    }
}
