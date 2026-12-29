import Foundation
import simd

enum PoseMath {
    // ARKit camera transforms are camera to world; the package wants them column major.
    static func columnMajor(_ m: simd_float4x4) -> [Float] {
        let c = m.columns
        return [c.0, c.1, c.2, c.3].flatMap { [$0.x, $0.y, $0.z, $0.w] }
    }

    // [fx, fy, cx, cy] from ARKit's column major 3x3 matrix.
    static func intrinsics(_ k: simd_float3x3) -> [Float] {
        [k.columns.0.x, k.columns.1.y, k.columns.2.x, k.columns.2.y]
    }

    static func position(_ m: simd_float4x4) -> SIMD3<Float> {
        SIMD3(m.columns.3.x, m.columns.3.y, m.columns.3.z)
    }

    // Angle in radians of the rotation that takes a to b.
    static func rotationAngle(from a: simd_float4x4, to b: simd_float4x4) -> Float {
        func rot(_ m: simd_float4x4) -> simd_float3x3 {
            simd_float3x3(SIMD3(m.columns.0.x, m.columns.0.y, m.columns.0.z),
                          SIMD3(m.columns.1.x, m.columns.1.y, m.columns.1.z),
                          SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z))
        }
        let d = rot(a).transpose * rot(b)
        let trace = d.columns.0.x + d.columns.1.y + d.columns.2.z
        return acos(min(1, max(-1, (trace - 1) / 2)))
    }

    // Meters per second and radians per second between two frames.
    static func speeds(from a: simd_float4x4, at ta: Double, to b: simd_float4x4, at tb: Double) -> (linear: Double, angular: Double) {
        let dt = tb - ta
        guard dt > 0 else { return (0, 0) }
        let dist = Double(simd_distance(position(a), position(b)))
        return (dist / dt, Double(rotationAngle(from: a, to: b)) / dt)
    }

    // Rough smear in pixels during the exposure, taking the scene to be about 2 m away.
    static func blurPixels(linear: Double, angular: Double, exposure: Double, fx: Double, distance: Double = 2) -> Double {
        (angular + linear / distance) * exposure * fx
    }
}
