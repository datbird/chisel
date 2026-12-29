#if targetEnvironment(simulator)
import SwiftUI
import SceneKit
import simd

// Simulator only: a camera that circles an imaginary box, with poses and depth to match.
@MainActor
final class DemoSource: FrameSource {
    var onFrame: ((FrameSample) -> Void)?
    var onHint: ((RoomHint?) -> Void)?
    var onFailure: ((String) -> Void)?

    nonisolated static let width = 640, height = 480

    private let lidar: Bool
    private let mode: CaptureMode
    private let interruptAfter: Double?
    private var timer: Timer?
    private var count = 0
    private var scanning: Int?
    let screen = DemoScreen()

    init(mode: CaptureMode, lidar: Bool, interruptAfter: Double? = nil) {
        self.mode = mode
        self.lidar = lidar
        self.interruptAfter = interruptAfter
    }

    var preview: AnyView { AnyView(DemoPreview(screen: screen)) }

    func start() {
        timer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.tick() }
        }
    }

    func beginScan() { scanning = count }

    func stop() {
        timer?.invalidate()
        timer = nil
    }

    private func tick() {
        count += 1
        // Acting out a call: the frames just stop.
        if let interruptAfter, let scanning, Double(count - scanning) / 30 > interruptAfter { return }
        guard let buffer = Self.buffer(step: count) else { return }
        screen.draw(buffer, every: count)
        onFrame?(Self.sample(buffer: buffer, step: count, lidar: lidar))
    }

    // Frame `step` of a slow circle, 1.5 m out and 1.4 m up, looking at the middle.
    nonisolated static func transform(step: Int) -> simd_float4x4 {
        let a = Float(step) / 30 * 0.3
        let eye = SIMD3<Float>(1.5 * sin(a), 1.4, 1.5 * cos(a))
        let target = SIMD3<Float>(0, 0.8, 0)
        let back = simd_normalize(eye - target)
        let right = simd_normalize(simd_cross(SIMD3(0, 1, 0), back))
        let up = simd_cross(back, right)
        return simd_float4x4(SIMD4(right, 0), SIMD4(up, 0), SIMD4(back, 0), SIMD4(eye, 1))
    }

    nonisolated static func sample(buffer: CVPixelBuffer, step: Int, lidar: Bool) -> FrameSample {
        FrameSample(pixelBuffer: buffer, time: Double(step) / 30, transform: transform(step: step),
                    intrinsics: [500, 500, Float(width) / 2, Float(height) / 2], exposure: 0.008, iso: 200,
                    tracking: step < 15 ? .initializing : .normal, ambientLumens: 900,
                    depth: lidar ? depth() : nil, confidence: lidar ? confidence() : nil)
    }

    nonisolated static func buffer(step: Int) -> CVPixelBuffer? {
        var out: CVPixelBuffer?
        CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA,
                            [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &out)
        guard let out else { return nil }
        CVPixelBufferLockBaseAddress(out, [])
        defer { CVPixelBufferUnlockBaseAddress(out, []) }
        guard let ctx = CGContext(data: CVPixelBufferGetBaseAddress(out), width: width, height: height,
                                  bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(out),
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        else { return nil }
        ctx.setFillColor(CGColor(red: 0.55, green: 0.6, blue: 0.66, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        ctx.setFillColor(CGColor(red: 0.45, green: 0.36, blue: 0.28, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: 190, height: height))   // the floor, seen sideways
        let x = 220 + CGFloat(sin(Double(step) / 40) * 30)
        ctx.setFillColor(CGColor(red: 0.85, green: 0.55, blue: 0.2, alpha: 1))
        ctx.fill(CGRect(x: 190, y: x - 60, width: 190, height: 170))
        return out
    }

    // 256 x 192, a ramp from 1 m to 3 m with an empty corner.
    nonisolated static func depth() -> CVPixelBuffer? {
        make(kCVPixelFormatType_DepthFloat32) { (p: UnsafeMutablePointer<Float>, x, y) in
            p.pointee = (x < 8 && y < 8) ? 0 : 1 + 2 * Float(x) / 255
        }
    }

    nonisolated static func confidence() -> CVPixelBuffer? {
        make(kCVPixelFormatType_OneComponent8) { (p: UnsafeMutablePointer<UInt8>, x, y) in
            p.pointee = (x < 8 && y < 8) ? 0 : (x < 128 ? 2 : 1)
        }
    }

    nonisolated private static func make<T>(_ format: OSType, fill: (UnsafeMutablePointer<T>, Int, Int) -> Void) -> CVPixelBuffer? {
        var out: CVPixelBuffer?
        CVPixelBufferCreate(nil, 256, 192, format, nil, &out)
        guard let out else { return nil }
        CVPixelBufferLockBaseAddress(out, [])
        defer { CVPixelBufferUnlockBaseAddress(out, []) }
        guard let base = CVPixelBufferGetBaseAddress(out) else { return nil }
        let stride = CVPixelBufferGetBytesPerRow(out)
        for y in 0..<192 {
            let row = (base + y * stride).bindMemory(to: T.self, capacity: 256)
            for x in 0..<256 { fill(row + x, x, y) }
        }
        return out
    }

    // A stand-in room. There is no room.json: only RoomPlan can write a real one.
    func finishRoom(into capture: Capture) async -> String? {
        stop()
        DemoModel.write(to: capture.roomUSDZURL, size: SCNVector3(4, 0.1, 3))
        return "Demo scan: no room.json"
    }
}

enum DemoModel {
    static func write(to url: URL, size: SCNVector3 = SCNVector3(0.4, 0.4, 0.4)) {
        let scene = SCNScene()
        let box = SCNBox(width: CGFloat(size.x), height: CGFloat(size.y), length: CGFloat(size.z), chamferRadius: 0.01)
        box.firstMaterial?.diffuse.contents = UIColor.orange
        scene.rootNode.addChildNode(SCNNode(geometry: box))
        _ = scene.write(to: url, options: nil, delegate: nil, progressHandler: nil)
    }
}

@MainActor @Observable
final class DemoScreen {
    var image: UIImage?

    func draw(_ buffer: CVPixelBuffer, every step: Int) {
        guard step % 3 == 0 else { return }
        let ci = CIImage(cvPixelBuffer: buffer).oriented(.right)
        if let cg = CIContext().createCGImage(ci, from: ci.extent) { image = UIImage(cgImage: cg) }
    }
}

struct DemoPreview: View {
    let screen: DemoScreen

    var body: some View {
        GeometryReader { geo in
            if let image = screen.image {
                Image(uiImage: image).resizable().scaledToFill()
                    .frame(width: geo.size.width, height: geo.size.height).clipped()
            }
        }
        .accessibilityHidden(true)
    }
}
#endif
