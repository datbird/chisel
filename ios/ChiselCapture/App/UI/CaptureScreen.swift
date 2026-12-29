import SwiftUI

// Video and room capture.
struct CaptureScreen: View {
    @State var model: CaptureModel
    let done: (Capture?) -> Void

    private var room: Bool { model.mode == .room }

    var body: some View {
        content
            .task { await model.prepare() }
            .onChange(of: model.phase) { _, phase in
                if case .done(let capture) = phase {
                    model.close()
                    done(capture)
                }
            }
            .onReceive(NotificationCenter.default.publisher(for: UIApplication.didEnterBackgroundNotification)) { _ in
                Task { await model.stop(reason: "Stopped early: the app went to the background.") }
            }
            .onDisappear { model.close() }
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
            model.source?.preview
        } top: {
            if model.phase == .ready {
                CloseButton { done(nil) }
            }
            Spacer()
            if model.phase == .recording {
                Label(Duration.seconds(model.elapsed).formatted(.time(pattern: .minuteSecond)), systemImage: "record.circle.fill")
                    .monospacedDigit()
                    .padding(.horizontal, 12).padding(.vertical, 8)
                    .background(.red, in: Capsule())
                    .accessibilityIdentifier("elapsed")
            }
        } bottom: {
            switch model.phase {
            case .ready:
                BigButton(title: room ? "Start scan" : "Start recording", symbol: "record.circle", tint: .red) {
                    model.startRecording()
                }
                .accessibilityIdentifier("record")
            case .recording:
                BigButton(title: room ? "Done" : "Stop recording", symbol: "stop.fill", tint: .red) {
                    Task { await model.stop(reason: nil) }
                }
                .accessibilityIdentifier("stop")
            case .saving:
                ProgressView(room ? "Building the room" : "Saving")
                    .padding().background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
            default:
                EmptyView()
            }
        }
    }
}
