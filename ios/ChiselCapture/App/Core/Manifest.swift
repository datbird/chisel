import Foundation

// The capture package contract lives in docs/capture-format.md. Keep these in step with it.

enum CaptureMode: String, Codable, CaseIterable, Identifiable {
    case room, subject, video
    var id: String { rawValue }
}

struct KnownSize: Codable, Equatable, Identifiable {
    var label: String
    var meters: Double
    var id: String { "\(label)|\(meters)" }

    // Accepts "0.6" or "0,6". Zero, negative and absurd values are refused.
    static func parseMeters(_ text: String) -> Double? {
        let cleaned = text.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: ",", with: ".")
        guard let v = Double(cleaned), v.isFinite, v > 0, v < 1000 else { return nil }
        return v
    }
}

struct Manifest: Codable, Equatable {
    var format = "chisel-capture"
    var version = 1
    var mode: CaptureMode
    var created: String
    var device: String
    var os: String
    var lidar: Bool
    var units = "m"
    var up = "y"
    var knownSizes: [KnownSize] = []
    var notes = ""
    var warnings: [String] = []

    enum CodingKeys: String, CodingKey {
        case format, version, mode, created, device, os, lidar, units, up, notes, warnings
        case knownSizes = "known_sizes"
    }

    mutating func addWarning(_ text: String) {
        if !warnings.contains(text) { warnings.append(text) }
    }

    static func timestamp(_ date: Date) -> String {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        return f.string(from: date)
    }

    var date: Date? { ISO8601DateFormatter().date(from: created) }

    func encoded() throws -> Data {
        let e = JSONEncoder()
        e.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return try e.encode(self)
    }
}

enum TrackingLabel: String, Codable {
    case normal, limited, none
}

// One line of poses.jsonl.
struct PoseRecord: Codable, Equatable {
    var frame: Int
    var t: Double
    var transform: [Float]
    var intrinsics: [Float]
    var width: Int
    var height: Int
    var tracking: TrackingLabel
    var exposure: Double?
    var iso: Double?

    func jsonLine() throws -> Data {
        let e = JSONEncoder()
        e.outputFormatting = [.sortedKeys]
        var data = try e.encode(self)
        data.append(0x0A)
        return data
    }
}
