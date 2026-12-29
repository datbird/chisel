import Foundation

// What this phone can do. Filled from the frameworks at run time.
struct DeviceSupport: Equatable {
    var worldTracking: Bool
    var lidar: Bool
    var roomPlan: Bool
    var objectCapture: Bool
    var photogrammetry: Bool

    static let fullLiDAR = DeviceSupport(worldTracking: true, lidar: true, roomPlan: true, objectCapture: true, photogrammetry: true)
    static let noLiDAR = DeviceSupport(worldTracking: true, lidar: false, roomPlan: false, objectCapture: false, photogrammetry: false)
}

enum ModeStatus: Equatable {
    case available
    case unavailable(String)

    var isAvailable: Bool { self == .available }
}

extension DeviceSupport {
    func status(_ mode: CaptureMode) -> ModeStatus {
        switch mode {
        case .room:
            if roomPlan { return .available }
            return .unavailable(lidar ? "This iPhone cannot scan rooms." : "Needs a LiDAR scanner, found on Pro models.")
        case .subject:
            if objectCapture && photogrammetry { return .available }
            return .unavailable(lidar ? "This iPhone cannot build 3D models." : "Needs a LiDAR scanner, found on Pro models.")
        case .video:
            return worldTracking ? .available : .unavailable("This device cannot track its position.")
        }
    }
}

extension CaptureMode {
    var title: String {
        switch self {
        case .room: return "Room"
        case .subject: return "Object"
        case .video: return "Video"
        }
    }

    var summary: String {
        switch self {
        case .room: return "Walls, doors, windows and furniture at true size."
        case .subject: return "A 3D model of one thing you can walk around."
        case .video: return "A walk-through recording with the phone's position."
        }
    }

    var symbol: String {
        switch self {
        case .room: return "square.split.bottomrightquarter"
        case .subject: return "cube"
        case .video: return "video"
        }
    }
}
