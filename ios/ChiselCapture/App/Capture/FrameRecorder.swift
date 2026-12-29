import Foundation
import AVFoundation
import CoreImage
import UIKit
import simd

// One camera frame with what ARKit knows about it.
struct FrameSample {
    var pixelBuffer: CVPixelBuffer
    var time: TimeInterval
    var transform: simd_float4x4
    var intrinsics: [Float]
    var exposure: Double?
    var iso: Double?
    var tracking: TrackingState
    var ambientLumens: Double?
    var depth: CVPixelBuffer?        // Float32 meters
    var confidence: CVPixelBuffer?   // UInt8 0, 1, 2

    var width: Int { CVPixelBufferGetWidth(pixelBuffer) }
    var height: Int { CVPixelBufferGetHeight(pixelBuffer) }
}

struct RecordingSummary {
    var frames = 0
    var depthFrames = 0
    var droppedFrames = 0
    var droppedDepth = 0
    var blurredFrames = 0
    var limitedFrames = 0
    var darkFrames = 0
    var error: String?

    var warnings: [String] {
        var out: [String] = []
        if blurredFrames > 0 { out.append("\(blurredFrames) blurred frames") }
        if limitedFrames > 0 { out.append("\(limitedFrames) frames with limited tracking") }
        if darkFrames > 0 { out.append("\(darkFrames) frames in low light") }
        if droppedFrames > frames / 10 && droppedFrames > 5 { out.append("\(droppedFrames) frames skipped because the phone was busy") }
        if let error { out.append("Recording stopped on an error: \(error)") }
        return out
    }
}

// Writes video.mov, poses.jsonl, depth/ and confidence/ as frames arrive. Nothing is held in memory.
// The frame number in poses and depth is always the index in the video, so a pose is written only
// for a frame the video took. When the phone falls behind, depth goes first.
// Safe across threads: state is confined to its queues, and the counters to the lock.
final class FrameRecorder: @unchecked Sendable {
    static let depthInterval = 0.2

    private let capture: Capture
    private let queue = DispatchQueue(label: "recorder", qos: .userInitiated)
    private let depthQueue = DispatchQueue(label: "recorder.depth", qos: .utility)
    private let lock = NSLock()
    private var pending = 0
    private var depthPending = 0
    private var closed = false

    // Only touched on `queue`.
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var poses: FileHandle?
    private var summary = RecordingSummary()
    private var firstTime: TimeInterval = 0
    private var lastTime: TimeInterval = -1
    private var lastDepthTime: TimeInterval = -1
    private var previous: (transform: simd_float4x4, time: TimeInterval)?

    // Called off the main thread when writing fails (disk full, encoder gone).
    var onFailure: ((String) -> Void)?

    init(capture: Capture) {
        self.capture = capture
    }

    func submit(_ sample: FrameSample) {
        lock.lock()
        // Two waiting frames is the limit: ARKit stalls if its buffers are held.
        let accept = !closed && pending < 2
        if accept { pending += 1 }
        lock.unlock()
        queue.async { [self] in
            if accept {
                write(sample)
                lock.lock(); pending -= 1; lock.unlock()
            } else {
                summary.droppedFrames += 1
            }
        }
    }

    func finish() async -> RecordingSummary {
        lock.withLock { closed = true }
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            queue.async { [self] in
                try? poses?.close()
                poses = nil
                guard let writer, writer.status == .writing else {
                    if let error = writer?.error, summary.error == nil { summary.error = error.localizedDescription }
                    done.resume()
                    return
                }
                input?.markAsFinished()
                writer.finishWriting { [self] in
                    queue.async { [self] in
                        if writer.status == .failed, summary.error == nil { summary.error = writer.error?.localizedDescription }
                        done.resume()
                    }
                }
            }
        }
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            depthQueue.async { done.resume() }
        }
        return queue.sync { summary }
    }

    private func write(_ s: FrameSample) {
        guard summary.error == nil, s.time > lastTime else { return }
        do {
            if writer == nil { try open(s) }
            guard let writer, let input, let adaptor, writer.status == .writing else {
                throw writer?.error ?? CocoaError(.fileWriteUnknown)
            }
            guard input.isReadyForMoreMediaData else {
                summary.droppedFrames += 1
                return
            }
            let time = CMTime(seconds: s.time - firstTime, preferredTimescale: 600_000)
            guard adaptor.append(s.pixelBuffer, withPresentationTime: time) else {
                throw writer.error ?? CocoaError(.fileWriteUnknown)
            }
            lastTime = s.time
            let frame = summary.frames
            summary.frames += 1

            let record = PoseRecord(frame: frame, t: s.time - firstTime,
                                    transform: PoseMath.columnMajor(s.transform), intrinsics: s.intrinsics,
                                    width: s.width, height: s.height, tracking: s.tracking.label,
                                    exposure: s.exposure, iso: s.iso)
            try poses?.write(contentsOf: record.jsonLine())
            count(s)
            if frame == 0 { savePreview(s.pixelBuffer) }
            saveDepth(s, frame: frame)
        } catch {
            summary.error = error.localizedDescription
            onFailure?(error.localizedDescription)
        }
    }

    private func count(_ s: FrameSample) {
        if s.tracking != .normal { summary.limitedFrames += 1 }
        if let lumens = s.ambientLumens, lumens < AdviceRules.lowLightLumens { summary.darkFrames += 1 }
        if let previous, let exposure = s.exposure {
            let v = PoseMath.speeds(from: previous.transform, at: previous.time, to: s.transform, at: s.time)
            let blur = PoseMath.blurPixels(linear: v.linear, angular: v.angular, exposure: exposure, fx: Double(s.intrinsics[0]))
            if blur > AdviceRules.blurLimitPixels { summary.blurredFrames += 1 }
        }
        previous = (s.transform, s.time)
    }

    private func open(_ s: FrameSample) throws {
        let writer = try AVAssetWriter(outputURL: capture.videoURL, fileType: .mov)
        // Fragments keep the file readable if the app is killed mid-recording.
        writer.movieFragmentInterval = CMTime(seconds: 2, preferredTimescale: 600)

        func settings(_ codec: AVVideoCodecType) -> [String: Any] {
            [AVVideoCodecKey: codec, AVVideoWidthKey: s.width, AVVideoHeightKey: s.height,
             AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: s.width * s.height * 6,
                AVVideoAllowFrameReorderingKey: false,
             ] as [String: Any]]
        }
        let codec: AVVideoCodecType = writer.canApply(outputSettings: settings(.hevc), forMediaType: .video) ? .hevc : .h264
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings(codec))
        input.expectsMediaDataInRealTime = true
        // The sensor is landscape and the app is portrait. A rotation tag turns playback upright
        // and leaves the stored pixels (which the intrinsics describe) alone.
        input.transform = CGAffineTransform(rotationAngle: .pi / 2)
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
        writer.add(input)
        guard writer.startWriting() else { throw writer.error ?? CocoaError(.fileWriteUnknown) }
        writer.startSession(atSourceTime: .zero)

        FileManager.default.createFile(atPath: capture.posesURL.path, contents: nil)
        poses = try FileHandle(forWritingTo: capture.posesURL)
        self.writer = writer
        self.input = input
        self.adaptor = adaptor
        firstTime = s.time
    }

    private func saveDepth(_ s: FrameSample, frame: Int) {
        guard let depth = s.depth, lastDepthTime < 0 || s.time - lastDepthTime >= Self.depthInterval - 0.005 else { return }
        lastDepthTime = s.time
        lock.lock()
        let busy = depthPending >= 2
        if !busy { depthPending += 1 }
        lock.unlock()
        if busy {
            summary.droppedDepth += 1
            return
        }
        // Copy out now so the camera's buffers are free; encode on the slower queue.
        let meters: [Float] = Self.copy(depth)
        let width = CVPixelBufferGetWidth(depth), height = CVPixelBufferGetHeight(depth)
        var conf: (values: [UInt8], width: Int, height: Int)?
        if let c = s.confidence {
            conf = (Self.copy(c), CVPixelBufferGetWidth(c), CVPixelBufferGetHeight(c))
        }
        summary.depthFrames += 1
        let name = String(format: "%06d.png", frame)
        let depthFolder = capture.depthFolder, confidenceFolder = capture.confidenceFolder
        depthQueue.async { [self] in
            Self.save(DepthImage.png16(DepthImage.millimeters(meters), width: width, height: height), in: depthFolder, name: name)
            if let conf {
                Self.save(DepthImage.png8(conf.values, width: conf.width, height: conf.height), in: confidenceFolder, name: name)
            }
            lock.lock(); depthPending -= 1; lock.unlock()
        }
    }

    private static func save(_ data: Data?, in folder: URL, name: String) {
        guard let data else { return }
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try? data.write(to: folder.appendingPathComponent(name), options: .atomic)
    }

    // Rows may be padded, so copy row by row.
    private static func copy<T: Numeric>(_ buffer: CVPixelBuffer) -> [T] {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer)
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        var out = [T](repeating: 0, count: width * height)
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return out }
        out.withUnsafeMutableBytes { raw in
            guard let dst = raw.baseAddress else { return }
            let row = width * MemoryLayout<T>.size
            for y in 0..<height { memcpy(dst + y * row, base + y * stride, row) }
        }
        return out
    }

    private func savePreview(_ buffer: CVPixelBuffer) {
        let image = CIImage(cvPixelBuffer: buffer).oriented(.right)
        let scale = 600 / image.extent.width
        let small = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        guard let cg = CIContext().createCGImage(small, from: small.extent),
              let jpeg = UIImage(cgImage: cg).jpegData(compressionQuality: 0.8) else { return }
        try? jpeg.write(to: capture.previewURL)
    }
}
