import Foundation
import UIKit
import AVFoundation
#if !targetEnvironment(simulator)
import ARKit
import RoomPlan
import RealityKit
import SwiftUI   // ObjectCaptureSession lives in the RealityKit and SwiftUI overlay
#endif

// Everything that differs between a phone and the simulator demo.
struct AppEnvironment {
    var support: DeviceSupport
    var demoCameraDenied = false
    var demoLowDisk = false
    var demoInterrupt = false

    var isDemo: Bool {
        #if targetEnvironment(simulator)
        return true
        #else
        return false
        #endif
    }

    @MainActor static func current() -> AppEnvironment {
        #if targetEnvironment(simulator)
        let args = ProcessInfo.processInfo.arguments
        var env = AppEnvironment(support: args.contains("-demoNoLiDAR") ? .noLiDAR : .fullLiDAR)
        env.demoCameraDenied = args.contains("-demoCameraDenied")
        env.demoLowDisk = args.contains("-demoLowDisk")
        env.demoInterrupt = args.contains("-demoInterrupt")
        return env
        #else
        return AppEnvironment(support: DeviceSupport(
            worldTracking: ARWorldTrackingConfiguration.isSupported,
            lidar: ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth),
            roomPlan: RoomCaptureSession.isSupported,
            objectCapture: ObjectCaptureSession.isSupported,
            photogrammetry: PhotogrammetrySession.isSupported))
        #endif
    }

    func cameraAllowed() async -> Bool {
        if isDemo { return !demoCameraDenied }
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: return true
        case .notDetermined: return await AVCaptureDevice.requestAccess(for: .video)
        default: return false
        }
    }

    func freeSpace() -> Int64 {
        demoLowDisk ? 100_000_000 : DiskSpace.free()
    }

    @MainActor func frameSource(for mode: CaptureMode) -> any FrameSource {
        #if targetEnvironment(simulator)
        return DemoSource(mode: mode, lidar: support.lidar, interruptAfter: demoInterrupt ? 2 : nil)
        #else
        return mode == .room ? RoomARSource() : VideoARSource()
        #endif
    }

    // A new manifest for this phone, with what is already known to be missing.
    @MainActor func manifest(mode: CaptureMode, date: Date = Date()) -> Manifest {
        var info = utsname()
        uname(&info)
        var machine = withUnsafeBytes(of: &info.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        if isDemo { machine = ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"] ?? machine }
        var m = Manifest(mode: mode, created: Manifest.timestamp(date), device: machine,
                         os: UIDevice.current.systemVersion, lidar: support.lidar)
        if isDemo { m.addWarning("Simulator demo data, not a real capture") }
        return m
    }
}
