import Foundation
import AVFoundation

// Each capture is a folder. The package files sit in it as docs/capture-format.md names them.
// capture-info.json and preview.jpg are the app's own and never go into the package.

struct CaptureInfo: Codable, Equatable {
    var name: String
    var finished: Bool
}

struct Capture: Identifiable, Equatable, Hashable {
    let folder: URL
    var info: CaptureInfo
    var manifest: Manifest
    var id: String { folder.lastPathComponent }

    static func == (a: Capture, b: Capture) -> Bool { a.id == b.id && a.info == b.info && a.manifest == b.manifest }
    func hash(into hasher: inout Hasher) { hasher.combine(id) }

    var videoURL: URL { folder.appendingPathComponent("video.mov") }
    var posesURL: URL { folder.appendingPathComponent("poses.jsonl") }
    var depthFolder: URL { folder.appendingPathComponent("depth") }
    var confidenceFolder: URL { folder.appendingPathComponent("confidence") }
    var imagesFolder: URL { folder.appendingPathComponent("images") }
    var checkpointFolder: URL { folder.appendingPathComponent("checkpoint") }
    var roomJSONURL: URL { folder.appendingPathComponent("room.json") }
    var roomUSDZURL: URL { folder.appendingPathComponent("room.usdz") }
    var modelURL: URL { folder.appendingPathComponent("model.usdz") }
    var objectPosesURL: URL { folder.appendingPathComponent("object_poses.json") }
    var previewURL: URL { folder.appendingPathComponent("preview.jpg") }

    var imageURLs: [URL] {
        let all = (try? FileManager.default.contentsOfDirectory(at: imagesFolder, includingPropertiesForKeys: nil)) ?? []
        return all.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    var hasModel: Bool { FileManager.default.fileExists(atPath: modelURL.path) }
}

final class CaptureStore {
    let root: URL
    private let fm = FileManager.default

    init(root: URL = CaptureStore.defaultRoot) {
        self.root = root
        try? fm.createDirectory(at: root, withIntermediateDirectories: true)
    }

    static var defaultRoot: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("Captures")
    }

    func create(manifest: Manifest, name: String) throws -> Capture {
        let stamp = manifest.created.replacingOccurrences(of: ":", with: "")
        let folder = root.appendingPathComponent("\(stamp)-\(UUID().uuidString.prefix(6))")
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        let capture = Capture(folder: folder, info: CaptureInfo(name: name, finished: false), manifest: manifest)
        try save(capture)
        return capture
    }

    func save(_ capture: Capture) throws {
        try capture.manifest.encoded().write(to: capture.folder.appendingPathComponent("manifest.json"), options: .atomic)
        try JSONEncoder().encode(capture.info).write(to: capture.folder.appendingPathComponent("capture-info.json"), options: .atomic)
    }

    func load(_ folder: URL) -> Capture? {
        guard let m = try? Data(contentsOf: folder.appendingPathComponent("manifest.json")),
              let manifest = try? JSONDecoder().decode(Manifest.self, from: m) else { return nil }
        let info = (try? Data(contentsOf: folder.appendingPathComponent("capture-info.json")))
            .flatMap { try? JSONDecoder().decode(CaptureInfo.self, from: $0) }
            ?? CaptureInfo(name: folder.lastPathComponent, finished: true)
        return Capture(folder: folder, info: info, manifest: manifest)
    }

    // Newest first.
    func list() -> [Capture] {
        let folders = (try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
        return folders.compactMap(load).sorted { ($0.manifest.created, $0.id) > ($1.manifest.created, $1.id) }
    }

    func delete(_ capture: Capture) throws {
        try fm.removeItem(at: capture.folder)
    }

    static func defaultName(mode: CaptureMode, date: Date) -> String {
        let f = DateFormatter()
        f.dateFormat = "MMM d, h.mm a"
        f.locale = Locale(identifier: "en_US_POSIX")
        return "\(mode.title) \(f.string(from: date))"
    }

    // A file name that is safe everywhere.
    static func fileName(for name: String) -> String {
        let bad = CharacterSet(charactersIn: "/\\:*?\"<>|").union(.controlCharacters)
        let cleaned = name.components(separatedBy: bad).joined(separator: "-")
            .trimmingCharacters(in: CharacterSet.whitespaces.union(CharacterSet(charactersIn: ".")))
        return cleaned.isEmpty ? "Capture" : String(cleaned.prefix(60))
    }

    // Package entries, in order. Anything else in the folder stays on the phone.
    func packageFiles(_ capture: Capture) -> [(name: String, url: URL)] {
        var out: [(String, URL)] = []
        for name in ["manifest.json", "video.mov", "poses.jsonl", "room.json", "room.usdz", "model.usdz", "object_poses.json"] {
            let url = capture.folder.appendingPathComponent(name)
            if fm.fileExists(atPath: url.path) { out.append((name, url)) }
        }
        for dir in ["depth", "confidence", "images"] {
            let names = (try? fm.contentsOfDirectory(atPath: capture.folder.appendingPathComponent(dir).path)) ?? []
            for n in names.sorted() where !n.hasPrefix(".") {
                out.append(("\(dir)/\(n)", capture.folder.appendingPathComponent(dir).appendingPathComponent(n)))
            }
        }
        return out
    }

    enum ExportError: LocalizedError {
        case noSpace(Int64)
        var errorDescription: String? {
            switch self {
            case .noSpace(let need): return "Not enough free space. About \(DiskSpace.text(need)) is needed."
            }
        }
    }

    // Zips the capture into one .chiselcap in the temporary folder.
    func export(_ capture: Capture, to directory: URL = FileManager.default.temporaryDirectory.appendingPathComponent("Export")) throws -> URL {
        try? fm.removeItem(at: directory)    // only one export is kept around
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)
        let files = packageFiles(capture)
        let need = files.reduce(Int64(0)) { $0 + Int64((try? $1.url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) }
        if DiskSpace.free() < need + 50_000_000 { throw ExportError.noSpace(need) }
        let out = directory.appendingPathComponent(Self.fileName(for: capture.info.name) + ".chiselcap")
        do {
            let zip = try ZipWriter(url: out)
            for f in files { try zip.add(file: f.url, as: f.name) }
            try zip.finish()
        } catch {
            try? fm.removeItem(at: out)
            throw error
        }
        return out
    }

    // MARK: Recovery

    // The app was killed mid-capture. Keep what reached the disk and say so.
    @discardableResult
    func recoverUnfinished() async -> [Capture] {
        var recovered: [Capture] = []
        for var capture in list() where !capture.info.finished {
            var frames = 0
            if fm.fileExists(atPath: capture.videoURL.path) {
                frames = await Self.frameCount(capture.videoURL)
                let size = (try? capture.videoURL.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                if frames > 0 {
                    trim(capture, to: frames)
                } else if size < 100_000 {
                    try? fm.removeItem(at: capture.videoURL)
                    trim(capture, to: 0)
                } else {
                    // Too much to throw away, even if it will not open here.
                    capture.manifest.addWarning("The video may not play.")
                }
            }
            if !fm.fileExists(atPath: capture.videoURL.path) && capture.imageURLs.isEmpty
                && !fm.fileExists(atPath: capture.roomJSONURL.path) {
                try? delete(capture)   // nothing was recorded
                continue
            }
            capture.info.finished = true
            capture.manifest.addWarning("The app closed during this capture. The end may be missing.")
            try? save(capture)
            recovered.append(capture)
        }
        return recovered
    }

    static func frameCount(_ video: URL) async -> Int {
        let asset = AVURLAsset(url: video)
        guard let track = try? await asset.loadTracks(withMediaType: .video).first,
              let reader = try? AVAssetReader(asset: asset) else { return 0 }
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        reader.add(output)
        guard reader.startReading() else { return 0 }
        var n = 0
        while let sample = output.copyNextSampleBuffer() { n += CMSampleBufferGetNumSamples(sample) }
        return n
    }

    // Makes poses and depth agree with the number of video frames.
    func trim(_ capture: Capture, to frames: Int) {
        if let text = try? String(contentsOf: capture.posesURL, encoding: .utf8) {
            let decoder = JSONDecoder()
            var kept = ""
            var n = 0
            for line in text.split(separator: "\n") where n < frames {
                guard (try? decoder.decode(PoseRecord.self, from: Data(line.utf8))) != nil else { break }
                kept += line + "\n"
                n += 1
            }
            try? kept.write(to: capture.posesURL, atomically: true, encoding: .utf8)
        }
        for dir in [capture.depthFolder, capture.confidenceFolder] {
            for name in (try? fm.contentsOfDirectory(atPath: dir.path)) ?? [] {
                if let index = Int((name as NSString).deletingPathExtension), index >= frames {
                    try? fm.removeItem(at: dir.appendingPathComponent(name))
                }
            }
        }
    }
}
