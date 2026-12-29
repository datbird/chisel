import Foundation
#if !targetEnvironment(simulator)
import RealityKit
#endif

// Turns an object capture's photos into model.usdz, on the phone.
enum ModelBuilder {
    // Written under another name first, so a build that is cut off never leaves a broken model.usdz.
    static func build(_ capture: Capture, progress: @escaping @MainActor (Double) -> Void) async throws {
        let partial = capture.folder.appendingPathComponent("model-partial.usdz")
        try? FileManager.default.removeItem(at: partial)
        defer { try? FileManager.default.removeItem(at: partial) }

        #if targetEnvironment(simulator)
        for step in 1...10 {
            try await Task.sleep(for: .milliseconds(150))
            await progress(Double(step) / 10)
        }
        await DemoModel.write(to: partial)
        #else
        var config = PhotogrammetrySession.Configuration()
        if FileManager.default.fileExists(atPath: capture.checkpointFolder.path) {
            config.checkpointDirectory = capture.checkpointFolder
        }
        let session = try PhotogrammetrySession(input: capture.imagesFolder, configuration: config)
        let outputs = session.outputs   // taken before processing, so no message is missed
        try session.process(requests: [.modelFile(url: partial, detail: .reduced), .poses])
        try await withTaskCancellationHandler {
            for try await output in outputs {
                switch output {
                case .requestProgress(.modelFile, let fraction):
                    await progress(fraction)
                case .requestComplete(_, .poses(let poses)):
                    save(poses, to: capture.objectPosesURL)
                case .requestError(.modelFile, let error):
                    throw error
                case .processingCancelled:
                    throw CancellationError()
                case .processingComplete:
                    return
                default:
                    break
                }
            }
        } onCancel: {
            session.cancel()
        }
        #endif
        guard FileManager.default.fileExists(atPath: partial.path) else { throw BuildError.noModel }
        try? FileManager.default.removeItem(at: capture.modelURL)
        try FileManager.default.moveItem(at: partial, to: capture.modelURL)
        try? FileManager.default.removeItem(at: capture.checkpointFolder)
    }

    enum BuildError: LocalizedError {
        case noModel
        var errorDescription: String? { "No model came out of these photos." }
    }

    #if !targetEnvironment(simulator)
    // Extra file: where each photo was taken, in the model's own space (not ARKit world space).
    private static func save(_ poses: PhotogrammetrySession.Poses, to url: URL) {
        let urls = poses.urlsBySample
        let list: [[String: Any]] = poses.posesBySample.sorted { $0.key < $1.key }.map { id, pose in
            let q = pose.rotation.vector
            return ["sample": id, "image": urls[id]?.lastPathComponent ?? "",
                    "translation": [pose.translation.x, pose.translation.y, pose.translation.z],
                    "rotation_xyzw": [q.x, q.y, q.z, q.w]]
        }
        let data = try? JSONSerialization.data(withJSONObject: list, options: [.prettyPrinted, .sortedKeys])
        try? data?.write(to: url, options: .atomic)
    }
    #endif
}
