import SwiftUI

/// "How many hits did you play?": the count the Mac checks its rows against (claim C6). It is the player's own
/// count, asked before the Mac has measured anything, and it starts at the last count given.
struct HitCountSheet: View {
    @ObservedObject var flow: RemoteFlow

    var body: some View {
        ScrollView {
            VStack(spacing: 12) {
                Text("How many hits did you play?")
                    .font(.title2.bold())
                Text(flow.clipName)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                counter
                if RemoteFlow.isTrialBlock(flow.block) {
                    Text("Trial block: the phone only sends this clip. The trial routine on the Mac coaches it.")
                        .font(.footnote)
                        .foregroundStyle(.yellow)
                }
                buttons
                Text("Count the racket hits on a real ball in this clip, not the feeds. The Mac checks its rows against your count.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
            }
            .padding()
            .frame(maxWidth: .infinity)
        }
    }

    private var counter: some View {
        HStack(spacing: 14) {
            stepButton("-5", step: -5, big: false)
            stepButton("-1", step: -1, big: true)
            Text(String(flow.count))
                .font(Font.system(size: 68, weight: .bold, design: .rounded).monospacedDigit())
                .frame(minWidth: 150)
                .accessibilityLabel(countWords)
            stepButton("+1", step: 1, big: true)
            stepButton("+5", step: 5, big: false)
        }
    }

    private var buttons: some View {
        HStack(spacing: 14) {
            Button("Send without a count") {
                flow.send(played: nil)
            }
            .buttonStyle(.bordered)
            Button(sendTitle) {
                flow.send(played: flow.count)
            }
            .buttonStyle(.borderedProminent)
        }
        .controlSize(.large)
    }

    private func stepButton(_ title: String, step: Int, big: Bool) -> some View {
        let spoken: String = step > 0 ? "Add \(step)" : "Take off \(-step)"
        return Button {
            flow.changeCount(by: step)
        } label: {
            Text(title)
                .font(big ? Font.largeTitle.bold() : Font.title2.bold())
                .frame(width: big ? 84 : 62, height: big ? 66 : 52)
        }
        .buttonStyle(.bordered)
        .accessibilityLabel(spoken)
    }

    private var countWords: String {
        flow.count == 1 ? "1 hit" : "\(flow.count) hits"
    }

    private var sendTitle: String {
        "Send: " + countWords
    }
}
