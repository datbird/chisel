import Foundation
import zlib

// A small streaming zip writer (stored, no compression: video and PNG are already compressed).
// Files are copied in chunks so a long video never sits in memory. Switches to zip64 when needed.
final class ZipWriter {
    private struct Entry {
        var name: Data
        var crc: UInt32
        var size: UInt64
        var offset: UInt64
    }

    private let handle: FileHandle
    private var entries: [Entry] = []
    private let zip64Limit: UInt64
    private let chunk = 1 << 20

    // zip64Limit is only lowered by tests.
    init(url: URL, zip64Limit: UInt64 = 0xFFFF_FFFF) throws {
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try FileHandle(forWritingTo: url)
        self.zip64Limit = zip64Limit
    }

    func add(file: URL, as name: String) throws {
        let input = try FileHandle(forReadingFrom: file)
        defer { try? input.close() }
        let size = try input.seekToEnd()
        try input.seek(toOffset: 0)

        let offset = try handle.offset()
        let nameData = Data(name.utf8)
        let big = size >= zip64Limit

        var header = Data()
        header.le32(0x0403_4B50)
        header.le16(big ? 45 : 20)
        header.le16(0x0800)              // UTF-8 names
        header.le16(0)                   // stored
        header.le32(Self.dosTime)
        let crcPosition = offset + UInt64(header.count)
        header.le32(0)                   // crc, patched below
        header.le32(big ? 0xFFFF_FFFF : UInt32(size))
        header.le32(big ? 0xFFFF_FFFF : UInt32(size))
        header.le16(UInt16(nameData.count))
        header.le16(big ? 20 : 0)
        header.append(nameData)
        if big {
            header.le16(1); header.le16(16); header.le64(size); header.le64(size)
        }
        try handle.write(contentsOf: header)

        var crc = crc32(0, nil, 0)
        var copied: UInt64 = 0
        while true {
            let more: Bool = try autoreleasepool {
                guard let part = try input.read(upToCount: chunk), !part.isEmpty else { return false }
                crc = part.withUnsafeBytes { crc32(crc, $0.bindMemory(to: Bytef.self).baseAddress, uInt(part.count)) }
                try handle.write(contentsOf: part)
                copied += UInt64(part.count)
                return true
            }
            if !more { break }
        }
        guard copied == size else { throw CocoaError(.fileReadCorruptFile) }

        let end = try handle.offset()
        try handle.seek(toOffset: crcPosition)
        var patch = Data()
        patch.le32(UInt32(crc))
        try handle.write(contentsOf: patch)
        try handle.seek(toOffset: end)
        entries.append(Entry(name: nameData, crc: UInt32(crc), size: size, offset: offset))
    }

    func finish() throws {
        let start = try handle.offset()
        for e in entries {
            let bigSize = e.size >= zip64Limit
            let bigOffset = e.offset >= zip64Limit
            var extra = Data()
            if bigSize { extra.le64(e.size); extra.le64(e.size) }
            if bigOffset { extra.le64(e.offset) }

            var h = Data()
            h.le32(0x0201_4B50)
            h.le16(45); h.le16(extra.isEmpty ? 20 : 45)
            h.le16(0x0800); h.le16(0)
            h.le32(Self.dosTime)
            h.le32(e.crc)
            h.le32(bigSize ? 0xFFFF_FFFF : UInt32(e.size))
            h.le32(bigSize ? 0xFFFF_FFFF : UInt32(e.size))
            h.le16(UInt16(e.name.count))
            h.le16(extra.isEmpty ? 0 : UInt16(extra.count + 4))
            h.le16(0); h.le16(0); h.le16(0); h.le32(0)
            h.le32(bigOffset ? 0xFFFF_FFFF : UInt32(e.offset))
            h.append(e.name)
            if !extra.isEmpty { h.le16(1); h.le16(UInt16(extra.count)); h.append(extra) }
            try handle.write(contentsOf: h)
        }
        let end = try handle.offset()
        let size = end - start
        let count = UInt64(entries.count)
        var tail = Data()
        if start >= zip64Limit || size >= zip64Limit || count >= 0xFFFF {
            tail.le32(0x0606_4B50); tail.le64(44); tail.le16(45); tail.le16(45)
            tail.le32(0); tail.le32(0); tail.le64(count); tail.le64(count); tail.le64(size); tail.le64(start)
            tail.le32(0x0706_4B50); tail.le32(0); tail.le64(end); tail.le32(1)
        }
        tail.le32(0x0605_4B50); tail.le16(0); tail.le16(0)
        tail.le16(UInt16(min(count, 0xFFFF))); tail.le16(UInt16(min(count, 0xFFFF)))
        tail.le32(size >= zip64Limit ? 0xFFFF_FFFF : UInt32(size))
        tail.le32(start >= zip64Limit ? 0xFFFF_FFFF : UInt32(start))
        tail.le16(0)
        try handle.write(contentsOf: tail)
        try handle.close()
    }

    // 1 January 2026, noon. The manifest carries the real date.
    private static let dosTime: UInt32 = (UInt32((2026 - 1980) << 9 | 1 << 5 | 1) << 16) | UInt32(12 << 11)
}

private extension Data {
    mutating func le16(_ v: UInt16) { Swift.withUnsafeBytes(of: v.littleEndian) { append(contentsOf: $0) } }
    mutating func le32(_ v: UInt32) { Swift.withUnsafeBytes(of: v.littleEndian) { append(contentsOf: $0) } }
    mutating func le64(_ v: UInt64) { Swift.withUnsafeBytes(of: v.littleEndian) { append(contentsOf: $0) } }
}
