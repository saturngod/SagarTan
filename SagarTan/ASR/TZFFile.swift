// Derived from tinyasr src/model.rs (GPL-3.0-or-later, https://github.com/dkaraush/tinyasr).
// Modified: ported to Swift; weights are expanded to Float32. See Credits/ThirdPartyNotices.md.
import Foundation

/// Reader for tinyasr's `.tzf` weight files (gzipped or not): integer settings, text settings, tensors stored as
/// Float32 or as int8/int4 codes with one scale per group of a row, and the vocabulary.
nonisolated struct TZFFile {
    enum LoadError: LocalizedError {
        case damaged
        case unsupported

        var errorDescription: String? {
            switch self {
            case .damaged: "The model file is damaged. Delete it and download it again."
            case .unsupported: "This TinyASR file needs a newer version of the app."
            }
        }
    }

    private enum Storage {
        case float(offset: Int)
        case integer(bits: Int, group: Int, row: Int, codes: Int, scales: Int, halfScales: Bool)
    }

    let settings: [String: Int]
    let text: [String: String]
    let pieces: [String]
    private let tensors: [String: (shape: [Int], storage: Storage)]
    private let data: Data

    init(url: URL) throws {
        let file = try Data(contentsOf: url, options: .alwaysMapped)
        data = file.starts(with: [0x1f, 0x8b]) ? try Self.gunzip(file) : file

        var r = Reader(data: data)
        guard data.count > 4, data.prefix(3).elementsEqual("TZF".utf8) else { throw LoadError.damaged }
        guard (UInt8(ascii: "3")...UInt8(ascii: "7")).contains(data[data.startIndex + 3]) else { throw LoadError.unsupported }
        r.position = 4

        var settings: [String: Int] = [:]
        for _ in 0..<(try r.u32()) {
            let key = try r.string()
            settings[key] = Int(Int32(truncatingIfNeeded: try r.u32()))
        }
        var text: [String: String] = [:]
        for _ in 0..<(try r.u32()) {
            let key = try r.string()
            text[key] = try r.string()
        }

        var tensors: [String: (shape: [Int], storage: Storage)] = [:]
        for _ in 0..<(try r.u32()) {
            let name = try r.string()
            let isInteger = try r.u8() == 1
            let dimensions = try r.u8()
            var shape: [Int] = []
            for _ in 0..<dimensions { shape.append(try r.u32()) }
            let count = try Self.product(shape)
            guard isInteger else {
                r.align()
                tensors[name] = (shape, .float(offset: try r.skip(try Self.product([count, 4]))))
                continue
            }
            let bits = try r.u8(), group = try r.u32(), scaleType = try r.u8()
            guard let rows = shape.first, count > 0, group > 0, bits == 8 || bits == 4 else { throw LoadError.damaged }
            r.align()
            let row = try Self.product([(count / rows - 1) / group + 1, group]) // padded to whole groups
            let total = try Self.product([rows, row])
            let codes = try r.skip(bits == 8 ? total : (total + 1) / 2)
            r.align()
            let scales = try r.skip(total / group * (scaleType == 1 ? 2 : 4))
            tensors[name] = (shape, .integer(bits: bits, group: group, row: row, codes: codes, scales: scales,
                                             halfScales: scaleType == 1))
        }
        var pieces: [String] = []
        for _ in 0..<(try r.u32()) { pieces.append(try r.string()) }
        self.settings = settings
        self.text = text
        self.tensors = tensors
        self.pieces = pieces
    }

    func setting(_ name: String, in range: ClosedRange<Int>) throws -> Int {
        guard let value = settings[name], range.contains(value) else { throw LoadError.damaged }
        return value
    }

    func has(_ name: String) -> Bool { tensors[name] != nil }

    func shape(_ name: String) throws -> [Int] {
        guard let tensor = tensors[name] else { throw LoadError.damaged }
        return tensor.shape
    }

    /// The tensor's values, row-major, which must number `count`.
    func values(_ name: String, count: Int) throws -> [Float] {
        guard let tensor = tensors[name], tensor.shape.reduce(1, *) == count, count > 0 else { throw LoadError.damaged }
        var out = [Float](repeating: 0, count: count)
        data.withUnsafeBytes { raw in
            switch tensor.storage {
            case let .float(offset):
                for i in 0..<count {
                    out[i] = Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: offset + 4 * i, as: UInt32.self)))
                }
            case let .integer(bits, group, row, codes, scales, halfScales):
                let rows = tensor.shape[0], columns = count / rows
                for r in 0..<rows {
                    for g in 0..<(row / group) {
                        let index = r * (row / group) + g
                        let scale = halfScales
                            ? Self.half(UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: scales + 2 * index, as: UInt16.self)))
                            : Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: scales + 4 * index, as: UInt32.self)))
                        for c in g * group..<min((g + 1) * group, columns) {
                            let i = r * row + c
                            let code: Int
                            if bits == 8 {
                                code = Int(Int8(bitPattern: raw[codes + i]))
                            } else {
                                let byte = raw[codes + i / 2]
                                code = Int(i % 2 == 0 ? byte & 15 : byte >> 4) - 8
                            }
                            out[r * columns + c] = Float(code) * scale
                        }
                    }
                }
            }
        }
        return out
    }

    func scalar(_ name: String) throws -> Float {
        let value = try values(name, count: 1)[0]
        guard value.isFinite else { throw LoadError.damaged }
        return value
    }

    // MARK: Parsing

    private struct Reader {
        let data: Data
        var position = 0

        mutating func skip(_ n: Int) throws -> Int {
            guard n >= 0, n <= data.count - position else { throw LoadError.damaged }
            defer { position += n }
            return position
        }

        mutating func align() { position += (4 - position % 4) % 4 }

        private mutating func integer(_ bytes: Int) throws -> Int {
            let at = try skip(bytes)
            return (0..<bytes).reduce(0) { $0 | Int(data[data.startIndex + at + $1]) << (8 * $1) }
        }

        mutating func u8() throws -> Int { try integer(1) }
        mutating func u32() throws -> Int { try integer(4) }

        mutating func string() throws -> String {
            let n = try integer(2)
            let at = data.startIndex + (try skip(n))
            guard let s = String(data: data[at..<at + n], encoding: .utf8) else { throw LoadError.damaged }
            return s
        }
    }

    private static func product(_ values: [Int]) throws -> Int {
        try values.reduce(1) {
            let (p, overflow) = $0.multipliedReportingOverflow(by: $1)
            if overflow { throw LoadError.damaged }
            return p
        }
    }

    /// IEEE half to Float (Float16 isn't available on Intel Macs).
    private static func half(_ h: UInt16) -> Float {
        let sign: Float = h >> 15 == 1 ? -1 : 1
        let exponent = Int(h >> 10 & 0x1f), fraction = Float(h & 0x3ff)
        if exponent == 0 { return sign * fraction * 0x1p-24 }
        if exponent == 31 { return fraction == 0 ? sign * .infinity : .nan }
        return sign * Float(sign: .plus, exponent: exponent - 15, significand: 1 + fraction / 1024)
    }

    /// Unpacks a single-member gzip file: skips its header and hands the raw deflate stream to Foundation.
    private static func gunzip(_ file: Data) throws -> Data {
        let bytes = Data(file) // zero-based
        guard bytes.count > 18, bytes[2] == 8 else { throw LoadError.damaged }
        let flags = bytes[3]
        var at = 10
        if flags & 4 != 0 { at += 2 + Int(bytes[10]) + Int(bytes[11]) << 8 }
        for flag: UInt8 in [8, 16] where flags & flag != 0 { // file name, comment: NUL-terminated
            guard at < bytes.count, let end = bytes[at...].firstIndex(of: 0) else { throw LoadError.damaged }
            at = end + 1
        }
        if flags & 2 != 0 { at += 2 }
        guard at < bytes.count - 8 else { throw LoadError.damaged }
        let size = bytes.suffix(4).reversed().reduce(0) { $0 << 8 | Int($1) }
        guard let out = try? (bytes[at..<bytes.count - 8] as NSData).decompressed(using: .zlib) as Data,
              out.count == size else { throw LoadError.damaged }
        return out
    }
}
