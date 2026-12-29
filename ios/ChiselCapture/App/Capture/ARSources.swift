#if !targetEnvironment(simulator)
import SwiftUI
import ARKit
import RealityKit
import RoomPlan

// Video mode: plain ARKit world tracking. Works on any iPhone, with depth where there is LiDAR.
@MainActor
final class VideoARSource: NSObject, FrameSource, ARSessionDelegate {
    var onFrame: ((FrameSample) -> Void)?
    var onHint: ((RoomHint?) -> Void)?
    var onFailure: ((String) -> Void)?

    private let session = ARSession()
    private lazy var poller = FramePoller(session: session)
    private lazy var view: ARView = {
        let view = ARView(frame: .zero, cameraMode: .ar, automaticallyConfigureSession: false)
        view.session = session
        return view
    }()

    var preview: AnyView { AnyView(HostedView(view: view)) }

    func start() {
        let config = ARWorldTrackingConfiguration()
        config.isLightEstimationEnabled = true
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            config.frameSemantics.insert(.sceneDepth)
        }
        _ = view
        session.delegate = self
        session.run(config)
        poller.onFrame = { [weak self] in self?.onFrame?($0) }
        poller.start()
    }

    func stop() {
        poller.stop()
        session.pause()
    }

    nonisolated func session(_ session: ARSession, didFailWithError error: Error) {
        let text = error.localizedDescription
        Task { @MainActor in self.onFailure?(text) }
    }
}

// Room mode: RoomPlan draws the scan on an ARSession we own, so the same frames get recorded.
@MainActor
final class RoomARSource: NSObject, FrameSource, RoomCaptureSessionDelegate {
    var onFrame: ((FrameSample) -> Void)?
    var onHint: ((RoomHint?) -> Void)?
    var onFailure: ((String) -> Void)?

    private let arSession = ARSession()
    private lazy var view = RoomCaptureView(frame: .zero, arSession: arSession)
    private var poller: FramePoller?
    private var running = false
    private var ended: (CapturedRoomData, Error?)?
    private var waiter: CheckedContinuation<(CapturedRoomData, Error?)?, Never>?

    var preview: AnyView { AnyView(HostedView(view: view)) }

    func start() {
        view.captureSession.delegate = self
    }

    func beginScan() {
        var config = RoomCaptureSession.Configuration()
        config.isCoachingEnabled = false   // our single advice line carries RoomPlan's hints
        view.captureSession.run(configuration: config)
        running = true
        let poller = FramePoller(session: view.captureSession.arSession)
        poller.onFrame = { [weak self] in self?.onFrame?($0) }
        poller.start()
        self.poller = poller
    }

    func stop() {
        poller?.stop()
        if running {
            running = false
            view.captureSession.stop(pauseARSession: true)
        }
    }

    func finishRoom(into capture: Capture) async -> String? {
        stop()
        guard let (data, error) = await endData() else { return "RoomPlan did not return a room." }
        do {
            let room = try await RoomBuilder(options: [.beautifyObjects]).capturedRoom(from: data)
            try JSONEncoder().encode(room).write(to: capture.roomJSONURL, options: .atomic)
            try room.export(to: capture.roomUSDZURL, exportOptions: .parametric)
        } catch {
            return "The room could not be built: \(error.localizedDescription)"
        }
        return error.map { "RoomPlan stopped early: \($0.localizedDescription)" }
    }

    // The data arrives through the delegate. Give it 30 seconds.
    private func endData() async -> (CapturedRoomData, Error?)? {
        if let ended { return ended }
        return await withCheckedContinuation { continuation in
            waiter = continuation
            Task { @MainActor in
                try? await Task.sleep(for: .seconds(30))
                self.waiter?.resume(returning: nil)
                self.waiter = nil
            }
        }
    }

    nonisolated func captureSession(_ session: RoomCaptureSession, didEndWith data: CapturedRoomData, error: Error?) {
        Task { @MainActor in
            self.ended = (data, error)
            if let waiter = self.waiter {
                self.waiter = nil
                waiter.resume(returning: (data, error))
            } else if self.running {
                // RoomPlan gave up on its own (room too big, phone too hot).
                self.running = false
                self.onFailure?(error?.localizedDescription ?? "The room scan ended.")
            }
        }
    }

    nonisolated func captureSession(_ session: RoomCaptureSession, didProvide instruction: RoomCaptureSession.Instruction) {
        let hint: RoomHint?
        switch instruction {
        case .moveCloseToWall: hint = .moveCloser
        case .moveAwayFromWall: hint = .moveAway
        case .slowDown: hint = .slowDown
        case .turnOnLight: hint = .moreLight
        case .lowTexture: hint = .lowTexture
        case .normal: hint = nil
        @unknown default: hint = nil
        }
        Task { @MainActor in self.onHint?(hint) }
    }
}

struct HostedView: UIViewRepresentable {
    let view: UIView
    func makeUIView(context: Context) -> UIView { view }
    func updateUIView(_ uiView: UIView, context: Context) {}
}
#endif
