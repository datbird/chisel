import Foundation

// Live advice: one short line at a time. Pure rules so they can be tested.

enum TrackingState: Equatable {
    case normal, initializing, excessiveMotion, lowDetail, relocalizing, lost

    var label: TrackingLabel {
        switch self {
        case .normal: return .normal
        case .lost: return .none
        default: return .limited
        }
    }
}

enum RoomHint: Equatable {
    case moveCloser, moveAway, slowDown, moreLight, lowTexture
}

struct AdviceInput {
    var mode: CaptureMode = .video
    var recording = false
    var tracking: TrackingState = .normal
    var ambientLumens: Double? = nil
    var linearSpeed: Double = 0
    var angularSpeed: Double = 0
    var blurPixels: Double = 0
    var hasLiDAR = true
    var roomHint: RoomHint? = nil
    var elapsed: Double = 0
}

struct Advice: Equatable {
    var text: String
    var priority: Int   // higher wins and shows at once
}

enum AdviceRules {
    static let lowLightLumens = 250.0
    static let blurLimitPixels = 6.0
    static let fastLinear = 0.8    // m/s
    static let fastAngular = 1.2   // rad/s

    static let knownSizeText = "Add something of known size, like a sheet of paper."
    static let lidarText = "A LiDAR iPhone gives true-scale walls."

    static func advise(_ i: AdviceInput) -> Advice {
        switch i.tracking {
        case .lost: return Advice(text: "Tracking lost. Point at something with detail.", priority: 6)
        case .relocalizing: return Advice(text: "Finding its place. Go back to where you were.", priority: 6)
        case .excessiveMotion: return Advice(text: "Slow down, tracking is struggling.", priority: 5)
        case .lowDetail: return Advice(text: "Aim at something with more detail.", priority: 5)
        case .initializing: return Advice(text: "Getting ready. Move the phone slowly.", priority: 4)
        case .normal: break
        }
        if i.roomHint == .moreLight || (i.ambientLumens.map { $0 < lowLightLumens } ?? false) {
            return Advice(text: "It is dark here. Turn on more light.", priority: 4)
        }
        if i.blurPixels > blurLimitPixels {
            return Advice(text: "Move slower, frames are blurred.", priority: 3)
        }
        if i.roomHint == .slowDown || i.linearSpeed > fastLinear || i.angularSpeed > fastAngular {
            return Advice(text: "Move slower.", priority: 3)
        }
        switch i.roomHint {
        case .moveCloser: return Advice(text: "Move closer to the wall.", priority: 2)
        case .moveAway: return Advice(text: "Step back from the wall.", priority: 2)
        case .lowTexture: return Advice(text: "Aim at something with more detail.", priority: 2)
        default: break
        }
        // Calm: take turns between the usual hint and, without LiDAR, the two ways to get true sizes.
        let turn = Int(i.elapsed / 6)
        if !i.hasLiDAR {
            switch turn % 3 {
            case 0: return Advice(text: knownSizeText, priority: 1)
            case 1: return Advice(text: lidarText, priority: 1)
            default: break
            }
        }
        if !i.recording {
            return Advice(text: i.mode == .room ? "Stand where you can see two walls, then start."
                                                : "Tap the red button to start.", priority: 0)
        }
        return Advice(text: i.mode == .room ? "Walk around and point at each wall."
                                            : "Walk slowly and keep things in view.", priority: 0)
    }
}

// Keeps a line on screen long enough to read. A more urgent line replaces it at once.
struct AdviceHold {
    var hold: Double = 1.5
    private(set) var current: Advice?
    private var since: Double = 0

    mutating func update(_ new: Advice, now: Double) -> Advice {
        if let cur = current, new != cur, new.priority <= cur.priority, now - since < hold {
            return cur
        }
        if new != current {
            current = new
            since = now
        }
        return new
    }
}
