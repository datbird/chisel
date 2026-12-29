import SwiftUI

struct SubjectScreen: View {
    @State var model: SubjectModel
    let done: (Capture?) -> Void
    @Environment(\.scenePhase) private var scenePhase
    @State private var leaving = false

    var body: some View {
        content
            .task { await model.prepare() }
            .onChange(of: model.phase) { _, phase in
                if case .done(let capture) = phase { done(capture) }
            }
            .onChange(of: scenePhase) { _, phase in
                if phase == .active { model.resume() }
            }
    }

    @ViewBuilder private var content: some View {
        switch model.phase {
        case .denied: CameraDeniedView { done(nil) }
        case .noSpace: NoSpaceView { done(nil) }
        case .failed(let message):
            ProblemView(title: "Capture stopped", symbol: "exclamationmark.triangle", message: message) { done(nil) }
        case .preparing: PreparingView()
        default: camera
        }
    }

    private var camera: some View {
        CameraLayout(advice: model.advice) {
            model.driver?.preview
        } top: {
            CloseButton {
                if model.shots == 0 {
                    model.discard()
                    done(nil)
                } else {
                    leaving = true
                }
            }
            Spacer()
            if model.shots > 0 {
                Text("\(model.shots) photos")
                    .monospacedDigit()
                    .padding(.horizontal, 12).padding(.vertical, 8)
                    .background(.regularMaterial, in: Capsule())
            }
        } bottom: {
            buttons
        }
        .alert("Stop this capture?", isPresented: $leaving) {
            Button("Save photos and stop") { model.keep(warning: "Stopped before the capture was finished") }
            Button("Delete photos", role: .destructive) {
                model.discard()
                done(nil)
            }
            Button("Keep capturing", role: .cancel) {}
        } message: {
            Text("You have \(model.shots) photos so far.")
        }
    }

    @ViewBuilder private var buttons: some View {
        switch model.stage {
        case .aiming:
            BigButton(title: "Next") { model.next() }
        case .framing:
            VStack {
                BigButton(title: "Start capture") { model.startCapture() }
                Button("Aim again") { model.startOver() }
                    .font(.headline)
                    .tint(.primary)
                    .padding(.horizontal, 20).padding(.vertical, 12)
                    .background(.regularMaterial, in: Capsule())
            }
        case .capturing:
            VStack {
                if model.loopDone {
                    BigButton(title: "Go around again") { model.newLoop() }
                }
                BigButton(title: "Finish") { model.finish() }
                    .disabled(model.shots < SubjectModel.fewestShots)
                    .accessibilityHint("Needs at least \(SubjectModel.fewestShots) photos")
            }
        case .starting, .finishing:
            ProgressView()
        case .completed, .failed:
            EmptyView()
        }
    }
}
