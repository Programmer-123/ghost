import SwiftUI

/// The phone-as-remote switches, shown in Upload to Mac under the address and the token.
///
/// "Send to Mac after Stop" lives in ContentView beside the address and the token, and comes in as a binding.
/// With it off the app behaves exactly as it did before: nothing is sent until you tap the button.
struct RemoteSettingsSection: View {
    @Binding var sendAfterStop: Bool
    @ObservedObject var flow: RemoteFlow
    @AppStorage(RemoteKeys.coachAfterSend) private var coachAfterSend = true
    @AppStorage(RemoteKeys.speakCue) private var speakCue = true

    var body: some View {
        Section {
            Toggle("Send to Mac after Stop", isOn: $sendAfterStop)
            Toggle("Ask the coach after sending", isOn: $coachAfterSend)
                .disabled(!sendAfterStop)
            Toggle("Speak the cue", isOn: $speakCue)
            NavigationLink("Rehearse with MOCK hits") {
                RehearsalView(flow: flow)
            }
        } header: {
            Text("After Stop")
        } footer: {
            Text("On: after Stop the phone asks how many hits you played, sends the clip, shows what the Mac measured, then asks the coach and speaks its cue. Off: nothing is sent until you tap the button below, as before. A trial block (T and two digits, like T07) is only ever sent: the phone never asks the coach about a trial. With Speak the cue off the phone's sound is never touched.")
        }
    }
}

/// Tests the whole chain at home, where there is no ball: the Mac's service, the coach, its voice and the
/// phone's sound. It asks the coach about the Mac's MOCK hits, so everything it shows is labelled MOCK.
struct RehearsalView: View {
    @ObservedObject var flow: RemoteFlow

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 8) {
                    LabelChip(label: "MOCK")
                    Text("Made-up hits on the Mac, not your swing.")
                        .font(.subheadline)
                }
                Text("This asks the Mac's coach about its MOCK hits, with no clip. It tests the Mac's service, the coach, its voice and the phone's sound. Afterwards, record a short clip and check that its sound is still there.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                if flow.rehearsing {
                    CoachCard(flow: flow)
                } else {
                    Button("Ask the coach about the MOCK hits") {
                        flow.rehearse()
                    }
                    .buttonStyle(.borderedProminent)
                }
            }
            .padding()
        }
        .navigationTitle("Rehearsal (MOCK)")
        .navigationBarTitleDisplayMode(.inline)
        .onDisappear {
            flow.endRehearsal()
        }
    }
}
