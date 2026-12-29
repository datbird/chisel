import XCTest
import ImageIO
@testable import ChiselCapture

private func scratch() -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("test-\(UUID().uuidString)")
    try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

private func manifest(_ mode: CaptureMode = .video) -> Manifest {
    Manifest(mode: mode, created: Manifest.timestamp(Date()), device: "test", os: "17.0", lidar: true)
}

// Feeds demo frames at about real speed, so the writer keeps up.
private func feed(_ recorder: FrameRecorder, frames: Int) async throws {
    for step in 0..<frames {
        let buffer = try XCTUnwrap(DemoSource.buffer(step: step))
        let sample = DemoSource.sample(buffer: buffer, step: step, lidar: true)
        recorder.submit(sample)
        try await Task.sleep(for: .milliseconds(20))
    }
}

private func poses(_ capture: Capture) throws -> [PoseRecord] {
    try String(contentsOf: capture.posesURL, encoding: .utf8).split(separator: "\n")
        .map { try JSONDecoder().decode(PoseRecord.self, from: Data($0.utf8)) }
}

final class DepthTests: XCTestCase {
    func testMillimeters() {
        XCTAssertEqual(DepthImage.millimeters([1.2344, 0, -1, .nan, .infinity, 65.535, 70]),
                       [1234, 0, 0, 0, 0, 65535, 0])
    }

    func testPNGKeepsSixteenBits() throws {
        let data = try XCTUnwrap(DepthImage.png16([0, 1, 256, 65535], width: 2, height: 2))
        let source = try XCTUnwrap(CGImageSourceCreateWithData(data as CFData, nil))
        let image = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
        XCTAssertEqual(image.bitsPerComponent, 16)
        XCTAssertEqual(image.bitsPerPixel, 16)
        XCTAssertNil(DepthImage.png16([1], width: 2, height: 2))
    }
}

final class RecorderTests: XCTestCase {
    func testFramesPosesAndDepthAgree() async throws {
        let store = CaptureStore(root: scratch())
        let capture = try store.create(manifest: manifest(), name: "t")
        let recorder = FrameRecorder(capture: capture)
        try await feed(recorder, frames: 90)
        let summary = await recorder.finish()

        XCTAssertNil(summary.error)
        XCTAssertGreaterThan(summary.frames, 60)
        let lines = try poses(capture)
        XCTAssertEqual(lines.count, summary.frames)
        XCTAssertEqual(lines.map(\.frame), Array(0..<summary.frames))
        XCTAssertEqual(lines.first?.t, 0)
        XCTAssertEqual(lines.first?.width, 640)
        let inVideo = await CaptureStore.frameCount(capture.videoURL)
        XCTAssertEqual(inVideo, summary.frames)

        // About five depth images a second over three seconds, each named for its video frame.
        let depth = try FileManager.default.contentsOfDirectory(atPath: capture.depthFolder.path).sorted()
        XCTAssertEqual(depth.count, summary.depthFrames)
        // A busy machine may drop depth (that is the design), so count the ones it tried.
        let tried = summary.depthFrames + summary.droppedDepth
        XCTAssertTrue((10...17).contains(tried), "\(tried)")
        XCTAssertGreaterThanOrEqual(depth.count, 3)
        XCTAssertEqual(depth, try FileManager.default.contentsOfDirectory(atPath: capture.confidenceFolder.path).sorted())
        XCTAssertEqual(depth.first, "000000.png")
        XCTAssertTrue(FileManager.default.fileExists(atPath: capture.previewURL.path))
    }

    // What is on disk while still recording is what survives if the app is killed.
    func testAKilledRecordingIsRecovered() async throws {
        let store = CaptureStore(root: scratch())
        let live = try store.create(manifest: manifest(), name: "live")
        let recorder = FrameRecorder(capture: live)
        try await feed(recorder, frames: 150)   // 5 seconds, past two movie fragments
        try await Task.sleep(for: .seconds(1))

        let dead = CaptureStore(root: scratch())
        try FileManager.default.copyItem(at: live.folder, to: dead.root.appendingPathComponent("killed"))
        _ = await recorder.finish()

        let recovered = await dead.recoverUnfinished()
        let capture = try XCTUnwrap(recovered.first)
        XCTAssertTrue(capture.info.finished)
        XCTAssertEqual(capture.manifest.warnings.count, 1)
        let frames = await CaptureStore.frameCount(capture.videoURL)
        XCTAssertGreaterThanOrEqual(frames, 60)
        XCTAssertEqual(try poses(capture).count, frames)
        for name in try FileManager.default.contentsOfDirectory(atPath: capture.depthFolder.path) {
            XCTAssertLessThan(Int(name.dropLast(4))!, frames)
        }
    }
}

final class StoreTests: XCTestCase {
    func testCreateListDelete() throws {
        let store = CaptureStore(root: scratch())
        let a = try store.create(manifest: manifest(.room), name: "A")
        XCTAssertEqual(store.list().map(\.info.name), ["A"])
        try store.delete(a)
        XCTAssertTrue(store.list().isEmpty)
    }

    func testAnEmptyUnfinishedCaptureIsRemoved() async throws {
        let store = CaptureStore(root: scratch())
        _ = try store.create(manifest: manifest(), name: "empty")
        let recovered = await store.recoverUnfinished()
        XCTAssertTrue(recovered.isEmpty)
        XCTAssertTrue(store.list().isEmpty)
    }

    func testAnUnreadableVideoIsOnlyRemovedWhenTiny() async throws {
        let store = CaptureStore(root: scratch())
        let big = try store.create(manifest: manifest(), name: "big")
        try Data(count: 200_000).write(to: big.videoURL)
        let small = try store.create(manifest: manifest(), name: "small")
        try Data(count: 10).write(to: small.videoURL)
        let recovered = await store.recoverUnfinished()
        XCTAssertEqual(recovered.map(\.info.name), ["big"])
        XCTAssertTrue(FileManager.default.fileExists(atPath: big.videoURL.path))
    }

    func testPhotosAloneAreWorthKeeping() async throws {
        let store = CaptureStore(root: scratch())
        let c = try store.create(manifest: manifest(.subject), name: "photos")
        try FileManager.default.createDirectory(at: c.imagesFolder, withIntermediateDirectories: true)
        try Data([1]).write(to: c.imagesFolder.appendingPathComponent("a.heic"))
        let recovered = await store.recoverUnfinished()
        XCTAssertEqual(recovered.count, 1)
    }

    func testOnlyPackageFilesAreShared() throws {
        let store = CaptureStore(root: scratch())
        let c = try store.create(manifest: manifest(), name: "My / room?")
        try Data([1]).write(to: c.previewURL)
        try Data([1]).write(to: c.folder.appendingPathComponent("model-partial.usdz"))
        try FileManager.default.createDirectory(at: c.depthFolder, withIntermediateDirectories: true)
        try Data([2]).write(to: c.depthFolder.appendingPathComponent("000000.png"))
        XCTAssertEqual(store.packageFiles(c).map(\.name), ["manifest.json", "depth/000000.png"])
        let out = try store.export(c, to: scratch())
        XCTAssertEqual(out.lastPathComponent, "My - room-.chiselcap")
        XCTAssertEqual(try Data(contentsOf: out).prefix(4), Data([0x50, 0x4B, 3, 4]))
    }

    func testFileNames() {
        XCTAssertEqual(CaptureStore.fileName(for: "  .. "), "Capture")
        XCTAssertEqual(CaptureStore.fileName(for: "a:b"), "a-b")
    }
}

final class ZipTests: XCTestCase {
    // Left in tmp/fixtures so the Linux check can open both with a real unzip.
    func testWritesFixtures() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("fixtures")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let source = folder.appendingPathComponent("source.bin")
        try Data((0..<3_000_000).map { UInt8(truncatingIfNeeded: $0 * 7) }).write(to: source)
        for (name, limit) in [("plain.zip", UInt64(0xFFFF_FFFF)), ("zip64.zip", UInt64(100))] {
            let zip = try ZipWriter(url: folder.appendingPathComponent(name), zip64Limit: limit)
            try zip.add(file: source, as: "a/one.bin")
            try zip.add(file: source, as: "two.bin")
            try zip.finish()
            let size = try folder.appendingPathComponent(name).resourceValues(forKeys: [.fileSizeKey]).fileSize
            XCTAssertGreaterThan(size ?? 0, 6_000_000)
        }
    }
}
