import Foundation

/// Minimal reader for .safetensors files holding float32 tensors.
nonisolated struct SafeTensors {
    struct Tensor {
        let shape: [Int]
        let values: [Float]
    }

    enum LoadError: LocalizedError {
        case badHeader
        case missing(String)
        case unsupported(String, String)

        var errorDescription: String? {
            switch self {
            case .badHeader: "The model file is damaged. Delete it and download it again."
            case let .missing(name): "The model file has no tensor named \(name)."
            case let .unsupported(name, type): "Tensor \(name) is \(type); only F32 is supported."
            }
        }
    }

    private let data: Data
    private let entries: [String: (dtype: String, shape: [Int], start: Int, end: Int)]
    private let dataStart: Int

    init(url: URL) throws {
        data = try Data(contentsOf: url, options: .alwaysMapped)
        guard data.count > 8 else { throw LoadError.badHeader }
        let headerLength = data.prefix(8).withUnsafeBytes { Int($0.loadUnaligned(as: UInt64.self).littleEndian) }
        guard 8 + headerLength <= data.count,
              let header = try JSONSerialization.jsonObject(with: data.subdata(in: 8..<8 + headerLength)) as? [String: Any]
        else { throw LoadError.badHeader }
        dataStart = 8 + headerLength

        var entries: [String: (String, [Int], Int, Int)] = [:]
        for (name, value) in header where name != "__metadata__" {
            guard let info = value as? [String: Any],
                  let dtype = info["dtype"] as? String,
                  let shape = info["shape"] as? [Int],
                  let offsets = info["data_offsets"] as? [Int], offsets.count == 2
            else { throw LoadError.badHeader }
            entries[name] = (dtype, shape, offsets[0], offsets[1])
        }
        self.entries = entries
    }

    func tensor(_ name: String) throws -> Tensor {
        guard let e = entries[name] else { throw LoadError.missing(name) }
        guard e.dtype == "F32" else { throw LoadError.unsupported(name, e.dtype) }
        let count = (e.end - e.start) / 4
        var values = [Float](repeating: 0, count: count)
        _ = values.withUnsafeMutableBytes { dst in
            data.copyBytes(to: dst, from: (dataStart + e.start)..<(dataStart + e.end))
        }
        return Tensor(shape: e.shape, values: values)
    }

    func values(_ name: String) throws -> [Float] { try tensor(name).values }
}
