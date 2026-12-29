import SwiftUI
import ARKit

// Where frames come from: ARKit on a phone, made-up frames in the simulator.
@MainActor
protocol FrameSource: AnyObject {
    var onFrame: ((FrameSample) -> Void)? { get set }
    var onHint: ((RoomHint?) -> Void)? { get set }
    // The session stopped by itself, or cannot go on.
    var onFailure: ((String) -> Void)? { get set }

    var preview: AnyView { get }
    func start()          // show the camera
    func beginScan()      // recording is about to start
    func stop()
    // Room mode: write room.json and room.usdz into the capture. Returns a warning if it could not.
    func finishRoom(into capture: Capture) async -> String?
}

extension FrameSource {
    func beginScan() {}
    func finishRoom(into capture: Capture) async -> String? { nil }
}

#if !targetEnvironment(simulator)

extension FrameSample {
    init(frame: ARFrame) {
        let camera = frame.camera
        let state: TrackingState
        switch camera.trackingState {
        case .normal: state = .normal
        case .notAvailable: state = .lost
        case .limited(.initializing): state = .initializing
        case .limited(.excessiveMotion): state = .excessiveMotion
        case .limited(.insufficientFeatures): state = .lowDetail
        case .limited(.relocalizing): state = .relocalizing
        case .limited: state = .lowDetail
        }
        let iso = (frame.exifData[kCGImagePropertyExifISOSpeedRatings as String] as? [NSNumber])?.first?.doubleValue
        self.init(pixelBuffer: frame.capturedImage, time: frame.timestamp, transform: camera.transform,
                  intrinsics: PoseMath.intrinsics(camera.intrinsics), exposure: camera.exposureDuration,
                  iso: iso, tracking: state, ambientLumens: frame.lightEstimate.map { Double($0.ambientIntensity) },
                  depth: frame.sceneDepth?.depthMap, confidence: frame.sceneDepth?.confidenceMap)
    }
}

// Reads the newest ARKit frame 30 times a second. Polling leaves the session's delegate to
// whoever owns it, which in room mode is RoomPlan.
@MainActor
final class FramePoller: NSObject {
    private var link: CADisplayLink?
    private var last: TimeInterval = 0
    private let session: ARSession
    var onFrame: ((FrameSample) -> Void)?

    init(session: ARSession) {
        self.session = session
    }

    func start() {
        stop()
        let link = CADisplayLink(target: self, selector: #selector(tick))
        link.preferredFrameRateRange = CAFrameRateRange(minimum: 30, maximum: 30, preferred: 30)
        link.add(to: .main, forMode: .common)
        self.link = link
    }

    func stop() {
        link?.invalidate()   // also breaks the link's hold on this object
        link = nil
    }

    @objc private func tick() {
        guard let frame = session.currentFrame, frame.timestamp > last else { return }
        last = frame.timestamp
        onFrame?(FrameSample(frame: frame))
    }
}
#endif
