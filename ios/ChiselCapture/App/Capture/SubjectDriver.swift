import SwiftUI

enum SubjectStage: Equatable {
    case starting, aiming, framing, capturing, finishing, completed
    case failed(String)
}

// What the object screen needs from Apple's Object Capture, or from the simulator stand-in.
@MainActor
protocol SubjectDriver: AnyObject {
    var onStage: ((SubjectStage) -> Void)? { get set }
    var onShots: ((Int) -> Void)? { get set }
    var onLoopDone: ((Bool) -> Void)? { get set }
    var onHint: ((String?) -> Void)? { get set }
    var preview: AnyView { get }

    func start(images: URL, checkpoint: URL)
    func detect() -> Bool    // false: no object found
    func redetect()
    func capture()
    func newLoop()
    func finish()
    func cancel()
    func resume()
}

#if !targetEnvironment(simulator)
import RealityKit

@MainActor
final class ObjectCaptureDriver: SubjectDriver {
    var onStage: ((SubjectStage) -> Void)?
    var onShots: ((Int) -> Void)?
    var onLoopDone: ((Bool) -> Void)?
    var onHint: ((String?) -> Void)?

    private let session = ObjectCaptureSession()
    private var watchers: [Task<Void, Never>] = []

    var preview: AnyView { AnyView(ObjectCaptureView(session: session)) }

    func start(images: URL, checkpoint: URL) {
        var config = ObjectCaptureSession.Configuration()
        config.checkpointDirectory = checkpoint
        let session = session
        watchers = [
            Task { [weak self] in
                for await state in session.stateUpdates { self?.onStage?(Self.stage(state)) }
            },
            Task { [weak self] in
                for await n in session.numberOfShotsTakenUpdates { self?.onShots?(n) }
            },
            Task { [weak self] in
                for await done in session.userCompletedScanPassUpdates { self?.onLoopDone?(done) }
            },
            Task { [weak self] in
                for await set in session.feedbackUpdates { self?.onHint?(Self.hint(set)) }
            },
        ]
        session.start(imagesDirectory: images, configuration: config)
    }

    func detect() -> Bool { session.startDetecting() }
    func redetect() { session.resetDetection() }
    func capture() { session.startCapturing() }
    func newLoop() {
        session.beginNewScanPass()
        onLoopDone?(false)
    }
    func finish() { session.finish() }

    func cancel() {
        watchers.forEach { $0.cancel() }
        if session.state != .completed { session.cancel() }
    }

    func resume() {
        if session.isPaused { session.resume() }
    }

    private static func stage(_ state: ObjectCaptureSession.CaptureState) -> SubjectStage {
        switch state {
        case .initializing: return .starting
        case .ready: return .aiming
        case .detecting: return .framing
        case .capturing: return .capturing
        case .finishing: return .finishing
        case .completed: return .completed
        case .failed(let error): return .failed(error.localizedDescription)
        @unknown default: return .starting
        }
    }

    private static func hint(_ set: Set<ObjectCaptureSession.Feedback>) -> String? {
        if set.contains(.environmentTooDark) || set.contains(.environmentLowLight) {
            return "It is dark here. Turn on more light."
        }
        if set.contains(.movingTooFast) { return "Move slower." }
        if set.contains(.outOfFieldOfView) { return "Keep the object in view." }
        if set.contains(.objectTooClose) { return "Move back a little." }
        if set.contains(.objectTooFar) { return "Move closer." }
        if set.contains(.overCapturing) { return "You have enough from this side." }
        return nil
    }
}
#else
// Simulator only: walks through the same stages and saves a few made-up photos.
@MainActor
final class DemoSubjectDriver: SubjectDriver {
    var onStage: ((SubjectStage) -> Void)?
    var onShots: ((Int) -> Void)?
    var onLoopDone: ((Bool) -> Void)?
    var onHint: ((String?) -> Void)?

    private let source = DemoSource(mode: .subject, lidar: true)
    private var images = URL(fileURLWithPath: "/")
    private var shots = 0
    private var timer: Timer?

    var preview: AnyView { source.preview }

    func start(images: URL, checkpoint: URL) {
        self.images = images
        try? FileManager.default.createDirectory(at: images, withIntermediateDirectories: true)
        source.start()
        onStage?(.aiming)
    }

    func detect() -> Bool { onStage?(.framing); return true }
    func redetect() { onStage?(.aiming) }

    func capture() {
        onStage?(.capturing)
        run()
    }

    func newLoop() {
        onLoopDone?(false)
        run()
    }

    private func run() {
        let goal = shots + 12
        timer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.shoot()
                if self.shots >= goal {
                    self.timer?.invalidate()
                    self.onLoopDone?(true)
                }
            }
        }
    }

    private func shoot() {
        guard let buffer = DemoSource.buffer(step: shots * 20) else { return }
        let ci = CIImage(cvPixelBuffer: buffer).oriented(.right)
        guard let cg = CIContext().createCGImage(ci, from: ci.extent),
              let data = UIImage(cgImage: cg).jpegData(compressionQuality: 0.8) else { return }
        shots += 1
        try? data.write(to: images.appendingPathComponent(String(format: "IMG_%04d.jpg", shots)))
        onShots?(shots)
    }

    func finish() {
        cancel()
        onStage?(.finishing)
        onStage?(.completed)
    }

    func cancel() {
        timer?.invalidate()
        source.stop()
    }

    func resume() {}
}
#endif
