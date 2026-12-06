import Foundation

/// A read-only memory-mapped file. Large models are used in place instead of copied into memory.
nonisolated final class MappedFile: @unchecked Sendable {
    let base: UnsafeRawPointer
    let count: Int

    init(url: URL) throws {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { throw CocoaError(.fileReadNoSuchFile, userInfo: [NSFilePathErrorKey: url.path]) }
        defer { close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_size > 0 else { throw CocoaError(.fileReadCorruptFile) }
        count = Int(info.st_size)
        guard let pointer = mmap(nil, count, PROT_READ, MAP_PRIVATE, fd, 0), pointer != MAP_FAILED else {
            throw CocoaError(.fileReadUnknown)
        }
        base = UnsafeRawPointer(pointer)
    }

    deinit { munmap(UnsafeMutableRawPointer(mutating: base), count) }

    func bytes(_ range: Range<Int>) -> UnsafeRawBufferPointer {
        UnsafeRawBufferPointer(start: base + range.lowerBound, count: range.count)
    }
}

/// float32 tensors read straight out of a memory-mapped .safetensors file.
nonisolated struct MappedSafeTensors: @unchecked Sendable {
    struct Tensor {
        let shape: [Int]
        let pointer: UnsafePointer<Float>
        var count: Int { shape.reduce(1, *) }
    }

    let file: MappedFile
    private let entries: [String: Tensor]

    init(url: URL) throws {
        file = try MappedFile(url: url)
        guard file.count > 8 else { throw SafeTensors.LoadError.badHeader }
        let headerLength = Int(file.base.loadUnaligned(as: UInt64.self).littleEndian)
        guard 8 + headerLength <= file.count else { throw SafeTensors.LoadError.badHeader }
        let headerData = Data(file.bytes(8..<8 + headerLength))
        guard let header = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw SafeTensors.LoadError.badHeader
        }
        let dataStart = 8 + headerLength
        var entries: [String: Tensor] = [:]
        for (name, value) in header where name != "__metadata__" {
            guard let info = value as? [String: Any], let dtype = info["dtype"] as? String,
                  let shape = info["shape"] as? [Int], let offsets = info["data_offsets"] as? [Int],
                  offsets.count == 2, dataStart + offsets[1] <= file.count
            else { throw SafeTensors.LoadError.badHeader }
            guard dtype == "F32" else { throw SafeTensors.LoadError.unsupported(name, dtype) }
            let start = dataStart + offsets[0]
            guard start % MemoryLayout<Float>.alignment == 0 else { throw SafeTensors.LoadError.badHeader }
            entries[name] = Tensor(shape: shape, pointer: (file.base + start).assumingMemoryBound(to: Float.self))
        }
        self.entries = entries
    }

    func tensor(_ name: String) throws -> Tensor {
        guard let t = entries[name] else { throw SafeTensors.LoadError.missing(name) }
        return t
    }
}
