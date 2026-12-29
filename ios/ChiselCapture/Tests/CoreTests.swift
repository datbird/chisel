import XCTest
import simd
@testable import ChiselCapture

final class ManifestTests: XCTestCase {
    func testKeysMatchTheContract() throws {
        var m = Manifest(mode: .video, created: "2026-12-29T03:00:00Z", device: "iPhone17,1", os: "27.1", lidar: true)
        m.knownSizes = [KnownSize(label: "floor tile", meters: 0.6)]
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: m.encoded()) as? [String: Any])
        XCTAssertEqual(Set(json.keys), ["format", "version", "mode", "created", "device", "os", "lidar",
                                        "units", "up", "known_sizes", "notes", "warnings"])
        XCTAssertEqual(json["format"] as? String, "chisel-capture")
        XCTAssertEqual(json["version"] as? Int, 1)
        XCTAssertEqual(json["mode"] as? String, "video")
        XCTAssertEqual(json["units"] as? String, "m")
        XCTAssertEqual(json["up"] as? String, "y")
        let size = try XCTUnwrap((json["known_sizes"] as? [[String: Any]])?.first)
        XCTAssertEqual(size["label"] as? String, "floor tile")
        XCTAssertEqual(size["meters"] as? Double, 0.6)
        XCTAssertEqual(try JSONDecoder().decode(Manifest.self, from: m.encoded()), m)
    }

    func testTimestampIsUTC() {
        XCTAssertEqual(Manifest.timestamp(Date(timeIntervalSince1970: 0)), "1970-01-01T00:00:00Z")
    }

    func testWarningsAreNotRepeated() {
        var m = Manifest(mode: .room, created: "", device: "", os: "", lidar: true)
        m.addWarning("a")
        m.addWarning("a")
        XCTAssertEqual(m.warnings, ["a"])
    }

    func testPoseLine() throws {
        let p = PoseRecord(frame: 3, t: 0.1, transform: Array(repeating: 1, count: 16), intrinsics: [1, 2, 3, 4],
                           width: 1920, height: 1440, tracking: .limited, exposure: 0.008, iso: 200)
        let line = try p.jsonLine()
        XCTAssertEqual(line.last, 0x0A)
        XCTAssertEqual(line.filter { $0 == 0x0A }.count, 1)
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: line) as? [String: Any])
        XCTAssertEqual(Set(json.keys), ["frame", "t", "transform", "intrinsics", "width", "height",
                                        "tracking", "exposure", "iso"])
        XCTAssertEqual(json["tracking"] as? String, "limited")
    }

    func testKnownSizeParsing() {
        XCTAssertEqual(KnownSize.parseMeters("0.6"), 0.6)
        XCTAssertEqual(KnownSize.parseMeters(" 0,6 "), 0.6)
        XCTAssertNil(KnownSize.parseMeters("0"))
        XCTAssertNil(KnownSize.parseMeters("-1"))
        XCTAssertNil(KnownSize.parseMeters("tile"))
        XCTAssertNil(KnownSize.parseMeters("inf"))
    }
}

final class PoseMathTests: XCTestCase {
    func testColumnMajorPutsTranslationLast() {
        var m = matrix_identity_float4x4
        m.columns.3 = SIMD4(1, 2, 3, 1)
        let a = PoseMath.columnMajor(m)
        XCTAssertEqual(a.count, 16)
        XCTAssertEqual(Array(a[12...15]), [1, 2, 3, 1])
        XCTAssertEqual(a[3], 0)
    }

    func testIntrinsics() {
        let k = simd_float3x3(SIMD3(1400, 0, 0), SIMD3(0, 1410, 0), SIMD3(960, 720, 1))
        XCTAssertEqual(PoseMath.intrinsics(k), [1400, 1410, 960, 720])
    }

    func testSpeeds() {
        var b = simd_float4x4(simd_quatf(angle: .pi / 2, axis: SIMD3(0, 1, 0)))
        b.columns.3 = SIMD4(3, 4, 0, 1)
        let v = PoseMath.speeds(from: matrix_identity_float4x4, at: 1, to: b, at: 3)
        XCTAssertEqual(v.linear, 2.5, accuracy: 1e-5)
        XCTAssertEqual(v.angular, .pi / 4, accuracy: 1e-4)
        XCTAssertEqual(PoseMath.speeds(from: b, at: 1, to: b, at: 1).linear, 0)
    }

    func testBlurGrowsWithExposure() {
        let short = PoseMath.blurPixels(linear: 0, angular: 1, exposure: 0.002, fx: 1400)
        let long = PoseMath.blurPixels(linear: 0, angular: 1, exposure: 0.016, fx: 1400)
        XCTAssertEqual(short, 2.8, accuracy: 1e-9)
        XCTAssertGreaterThan(long, AdviceRules.blurLimitPixels)
    }

    func testDemoCameraLooksAtTheMiddle() {
        let t = DemoSource.transform(step: 0)
        let forward = -SIMD3(t.columns.2.x, t.columns.2.y, t.columns.2.z)   // camera looks down -Z
        let toTarget = simd_normalize(SIMD3<Float>(0, 0.8, 0) - PoseMath.position(t))
        XCTAssertEqual(simd_dot(forward, toTarget), 1, accuracy: 1e-5)
        XCTAssertGreaterThan(t.columns.1.y, 0)   // +Y up
        XCTAssertEqual(simd_determinant(t), 1, accuracy: 1e-5)   // right handed
    }
}

final class AdviceTests: XCTestCase {
    private func text(_ change: (inout AdviceInput) -> Void) -> String {
        var i = AdviceInput(recording: true)
        change(&i)
        return AdviceRules.advise(i).text
    }

    func testTrackingComesFirst() {
        XCTAssertEqual(text { $0.tracking = .lost; $0.ambientLumens = 10 }, "Tracking lost. Point at something with detail.")
        XCTAssertEqual(text { $0.tracking = .excessiveMotion }, "Slow down, tracking is struggling.")
        XCTAssertEqual(text { $0.tracking = .lowDetail }, "Aim at something with more detail.")
    }

    func testLightBlurAndSpeed() {
        XCTAssertEqual(text { $0.ambientLumens = 100 }, "It is dark here. Turn on more light.")
        XCTAssertEqual(text { $0.blurPixels = 20 }, "Move slower, frames are blurred.")
        XCTAssertEqual(text { $0.linearSpeed = 2 }, "Move slower.")
        XCTAssertEqual(text { $0.angularSpeed = 3 }, "Move slower.")
        XCTAssertEqual(text { $0.roomHint = .moveAway }, "Step back from the wall.")
    }

    func testWithoutLiDARTheTipsTakeTurns() {
        XCTAssertEqual(text { $0.hasLiDAR = false; $0.elapsed = 1 }, AdviceRules.knownSizeText)
        XCTAssertEqual(text { $0.hasLiDAR = false; $0.elapsed = 7 }, AdviceRules.lidarText)
        XCTAssertEqual(text { $0.hasLiDAR = false; $0.elapsed = 13 }, "Walk slowly and keep things in view.")
        XCTAssertEqual(text { $0.elapsed = 1 }, "Walk slowly and keep things in view.")
    }

    func testALineStaysLongEnoughToRead() {
        var hold = AdviceHold()
        let calm = Advice(text: "calm", priority: 0), fast = Advice(text: "fast", priority: 3)
        XCTAssertEqual(hold.update(calm, now: 0), calm)
        XCTAssertEqual(hold.update(fast, now: 0.1), fast)    // urgent replaces at once
        XCTAssertEqual(hold.update(calm, now: 0.5), fast)    // and stays
        XCTAssertEqual(hold.update(calm, now: 2), calm)
    }
}

final class CapabilityTests: XCTestCase {
    func testLiDARPhoneGetsEverything() {
        for mode in CaptureMode.allCases { XCTAssertEqual(DeviceSupport.fullLiDAR.status(mode), .available) }
    }

    func testOtherPhonesGetVideoAndAReason() {
        let s = DeviceSupport.noLiDAR
        XCTAssertEqual(s.status(.video), .available)
        XCTAssertEqual(s.status(.room), .unavailable("Needs a LiDAR scanner, found on Pro models."))
        XCTAssertEqual(s.status(.subject), .unavailable("Needs a LiDAR scanner, found on Pro models."))
    }

    func testLiDARWithoutPhotogrammetry() {
        var s = DeviceSupport.fullLiDAR
        s.photogrammetry = false
        XCTAssertEqual(s.status(.subject), .unavailable("This iPhone cannot build 3D models."))
    }
}
