// Derived from Nara SAR's transcribe.py (Apache-2.0, Copyright 2026 Nara contributors).
// Modified: ported to Swift, with per-chunk caching for live dictation. See Credits/ThirdPartyNotices.md.
import Foundation

/// Nara SAR (Burmese/English, fine-tuned from Meta omniASR-CTC-300M) run natively:
/// the acoustic model on Accelerate plus the original beam decoder, LM and syllable gate.
/// Powered by Nara SAR — https://naraaudio.app
nonisolated final class NaraEngine: SpeechEngine, @unchecked Sendable {
    static let files = ["model.safetensors", "sar.json", "language.lm"]

    private let acoustic: NaraAcoustic
    private let decoder: NaraDecoder
    private let lock = NSLock()
    /// Finished chunks keep their text, so live re-transcription only redoes the last chunk.
    private var chunkCache: [ChunkKey: String] = [:]
    private struct ChunkKey: Hashable { let start: Int; let end: Int; let checksum: Double }

    enum EngineError: LocalizedError {
        case mismatchedConfig
        case badOutput
        var errorDescription: String? {
            switch self {
            case .mismatchedConfig: "These Nara SAR files don't match this app's decoder settings."
            case .badOutput: "Nara SAR produced invalid output."
            }
        }
    }

    init(directory: URL) throws {
        let configData = try Data(contentsOf: directory.appendingPathComponent("sar.json"))
        guard let config = try JSONSerialization.jsonObject(with: configData) as? [String: Any],
              config["checkpoint"] as? String == "run3-step_6000",
              config["sampleRate"] as? Int == 16_000, config["blankId"] as? Int == 0,
              config["vocabSize"] as? Int == NaraAcoustic.vocabSize,
              config["beam"] as? Int == NaraDecoder.beamSize, config["topk"] as? Int == NaraDecoder.topK,
              (config["alpha"] as? Double) == NaraDecoder.alpha, (config["beta"] as? Double) == 0,
              let map = config["id2char"] as? [String: String]
        else { throw EngineError.mismatchedConfig }

        var id2char: [Int: Unicode.Scalar] = [:]
        for (key, value) in map {
            if let id = Int(key), value.unicodeScalars.count == 1 { id2char[id] = value.unicodeScalars.first! }
        }
        acoustic = try NaraAcoustic(url: directory.appendingPathComponent("model.safetensors"))
        decoder = NaraDecoder(id2char: id2char,
                              languageModel: try NaraLanguageModel(url: directory.appendingPathComponent("language.lm")))
    }

    func transcribe(_ samples: [Float]) throws -> String {
        guard samples.count >= 4_000 else { return "" } // under 0.25 s
        lock.lock()
        defer { lock.unlock() }

        var parts: [String] = []
        var used: Set<ChunkKey> = []
        for (start, end) in Self.chunks(samples) {
            let slice = samples[start..<end]
            let key = ChunkKey(start: start, end: end, checksum: slice.reduce(0.0) { $0 + Double($1) * 0.5 + Double(abs($1)) })
            used.insert(key)
            let text: String
            if let cached = chunkCache[key] {
                text = cached
            } else {
                text = try transcribeChunk(Array(slice))
                chunkCache[key] = text
            }
            if !text.isEmpty { parts.append(text) }
        }
        chunkCache = chunkCache.filter { used.contains($0.key) } // keep only this recording's chunks
        return parts.joined(separator: " ")
    }

    private func transcribeChunk(_ chunk: [Float]) throws -> String {
        let values = Self.normalize(chunk)
        guard values.contains(where: { abs($0) > 1e-5 }) else { return "" }
        let (frames, logits) = try acoustic(values)
        guard frames > 0 else { return "" }
        let vocab = NaraAcoustic.vocabSize
        guard logits.count == frames * vocab, logits.allSatisfy(\.isFinite) else { throw EngineError.badOutput }
        let rows = (0..<frames).map { Self.topK(logits, offset: $0 * vocab, count: vocab) }
        return try decoder.decode(rows).trimmingCharacters(in: .whitespaces)
    }

    /// Top-10 (id, logit), highest first; ties keep the lower id, like a stable argsort.
    private static func topK(_ logits: [Float], offset: Int, count: Int) -> [(Int, Float)] {
        let k = NaraDecoder.topK
        var best: [(Int, Float)] = []
        best.reserveCapacity(k + 1)
        logits.withUnsafeBufferPointer { p in
            for id in 0..<count {
                let v = p[offset + id]
                if best.count == k, v <= best[k - 1].1 { continue }
                var at = best.count
                while at > 0, best[at - 1].1 < v { at -= 1 }
                best.insert((id, v), at: at)
                if best.count > k { best.removeLast() }
            }
        }
        return best
    }

    /// Zero mean, unit variance (epsilon 1e-5), computed in double precision.
    private static func normalize(_ samples: [Float]) -> [Float] {
        let mean = samples.reduce(0.0) { $0 + Double($1) } / Double(samples.count)
        var squares = 0.0
        for s in samples { let d = Double(s) - mean; squares += d * d }
        let scale = 1 / (squares / Double(samples.count) + 1e-5).squareRoot()
        return samples.map { Float((Double($0) - mean) * scale) }
    }

    /// Chunks of up to 10 s, split at the quietest 0.2 s window in the last 2 s, as transcribe.py does.
    static func chunks(_ samples: [Float]) -> [(Int, Int)] {
        var result: [(Int, Int)] = []
        var start = 0
        while start < samples.count {
            var end = min(start + 160_000, samples.count)
            if end < samples.count {
                let limit = end
                var quietest = Double.infinity
                var at = limit - 32_000
                while at <= limit - 3_200 {
                    var energy = 0.0
                    for i in at..<min(at + 3_200, samples.count) { energy += Double(samples[i]) * Double(samples[i]) }
                    if energy < quietest {
                        quietest = energy
                        end = max(start + 128_000, at + 1_600)
                    }
                    at += 320
                }
            }
            if samples.count - end < 4_000 { end = samples.count }
            result.append((start, end))
            start = end
        }
        return result
    }
}
