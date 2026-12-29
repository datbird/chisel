import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

enum DepthImage {
    // Meters to millimeters. 0 means no reading (also anything past 65.535 m).
    static func millimeters(_ meters: [Float]) -> [UInt16] {
        meters.map { m in
            guard m.isFinite, m > 0 else { return 0 }
            let mm = (m * 1000).rounded()
            return mm <= 65535 ? UInt16(mm) : 0
        }
    }

    static func png16(_ values: [UInt16], width: Int, height: Int) -> Data? {
        let data = values.map { $0.littleEndian }.withUnsafeBytes { Data($0) }
        return png(data, width: width, height: height, bits: 16,
                   info: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue).union(.byteOrder16Little))
    }

    static func png8(_ values: [UInt8], width: Int, height: Int) -> Data? {
        png(Data(values), width: width, height: height, bits: 8,
            info: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue))
    }

    private static func png(_ data: Data, width: Int, height: Int, bits: Int, info: CGBitmapInfo) -> Data? {
        guard width > 0, height > 0, data.count == width * height * bits / 8,
              let provider = CGDataProvider(data: data as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: bits, bitsPerPixel: bits,
                                  bytesPerRow: width * bits / 8, space: CGColorSpaceCreateDeviceGray(),
                                  bitmapInfo: info, provider: provider, decode: nil,
                                  shouldInterpolate: false, intent: .defaultIntent) else { return nil }
        let out = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(dest, image, nil)
        return CGImageDestinationFinalize(dest) ? out as Data : nil
    }
}
