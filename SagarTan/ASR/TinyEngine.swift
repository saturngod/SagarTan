// Derived from tinyasr src/model.rs, src/text.rs and src/session.rs (GPL-3.0-or-later,
// https://github.com/dkaraush/tinyasr).
// Modified: ported to Swift on Accelerate, one language, no VAD, with per-piece caching for live dictation.
// See Credits/ThirdPartyNotices.md.
import Accelerate
import Foundation

/// TinyASR's Burmese model (TelegramMessenger/TinyASR) run natively: a Zapformer encoder and a transducer
/// that predicts each token together with how far to jump ahead (TDT), decoded with a beam search.
nonisolated final class TinyEngine: SpeechEngine, @unchecked Sendable {
    static let files = ["my.tzf.gz"]

    private static let rate = 16_000
    /// The longest audio the model hears at once, as in tinyasr.
    private static let maxPiece = 20 * rate
    /// Silence after the audio: the model writes the last word only once it has heard some.
    private static let tail = rate * 4 / 5

    private let fbank = TinyFbank()
    private let encoder: TinyEncoder
    private let decoder: TinyDecoder
    private let lock = NSLock()
    /// Finished pieces keep their text, so live re-transcription only redoes the last one.
    private var cache: [[Float]: String] = [:]

    init(directory: URL) throws {
        let file = try TZFFile(url: directory.appendingPathComponent(Self.files[0]))
        guard file.text["arch"] == "zapformer", file.settings["n_langs"] == 1, !file.has("decoder.lstm.weight_ih_l0")
        else { throw TZFFile.LoadError.unsupported }
        encoder = try TinyEncoder(file)
        decoder = try TinyDecoder(file, encoderDim: encoder.outputDim)
    }

    func transcribe(_ samples: [Float]) throws -> String {
        guard samples.count >= Self.rate / 4 else { return "" }
        lock.lock()
        defer { lock.unlock() }

        var used: [[Float]: String] = [:]
        var parts: [String] = []
        for range in Self.pieces(samples) {
            let piece = Array(samples[range])
            let text = cache[piece] ?? decoder.text(tokens(piece))
            used[piece] = text
            if !text.isEmpty { parts.append(text) }
        }
        cache = used // keep only this recording's pieces
        return parts.joined(separator: " ")
    }

    /// Token ids for one piece of audio.
    func tokens(_ piece: [Float]) -> [Int] {
        let (frames, features) = fbank(piece + [Float](repeating: 0, count: Self.tail))
        let (count, encoded) = encoder(features, frames: frames)
        return decoder.search(encoded, frames: count)
    }

    /// Cuts long audio into pieces of up to 20 s, at the quietest 0.2 s in the last 5 s of each.
    static func pieces(_ samples: [Float]) -> [Range<Int>] {
        let window = rate / 5, hop = window / 4
        var result: [Range<Int>] = []
        var start = 0
        while samples.count - start > maxPiece {
            var quietest = Float.infinity, cut = start + maxPiece
            samples.withUnsafeBufferPointer { p in
                for at in stride(from: start + maxPiece * 3 / 4, through: start + maxPiece - window, by: hop) {
                    var energy: Float = 0
                    vDSP_svesq(p.baseAddress! + at, 1, &energy, vDSP_Length(window))
                    if energy < quietest { (quietest, cut) = (energy, at + window / 2) }
                }
            }
            result.append(start..<cut)
            start = cut
        }
        result.append(start..<samples.count)
        return result
    }
}

/// The transducer's text side: a small convolutional network over the last tokens, the joiner, and the search.
nonisolated struct TinyDecoder {
    private static let beam = 4
    private static let blank = 0
    /// The end-of-utterance token, which is not text.
    private static let endOfUtterance = 12
    /// Rounds of tokens that take no time on one frame before the search is forced on.
    private static let maxZeroDurations = 5

    private let pieces: [String]
    private let vocabulary: Int
    private let dim: Int
    /// Tokens the network sees, the first convolution's kernel and the second's.
    private let context: Int, kernel1: Int, kernel2: Int
    private let embedding: [Float] // vocabulary × dim
    private let conv1: [Float] // dim × 4 × kernel1, in groups of 4 channels
    private let conv2: [Float] // dim × kernel2
    private let conv2Bias: [Float]
    private let conv2In: Linear, conv2Out: Linear
    private let conv2Gate: Float
    private let languageVector: [Float]
    private let encoderProjection: Linear, decoderProjection: Linear
    private let tokenOutput: Linear, durationOutput: Linear

    init(_ file: TZFFile, encoderDim: Int) throws {
        pieces = file.pieces
        let shape = try file.shape("decoder.embedding.weight")
        guard shape.count == 2, shape[1] > 0, shape[1] % 4 == 0 else { throw TZFFile.LoadError.damaged }
        let dim = shape[1]
        self.dim = dim
        context = try file.setting("context", in: 1...16)
        kernel2 = try file.setting("dec_conv2_k", in: 2...context)
        kernel1 = context - kernel2 + 1
        embedding = try file.values("decoder.embedding.weight", count: shape[0] * dim)
        conv1 = try file.values("decoder.conv.weight", count: dim * 4 * kernel1)
        conv2 = try file.values("decoder.conv2_dw.weight", count: dim * kernel2)
        conv2Bias = try file.values("decoder.conv2_dw.bias", count: dim)
        conv2In = try Linear(file, "decoder.conv2_in", inputs: dim, outputs: dim)
        conv2Out = try Linear(file, "decoder.conv2_out", inputs: dim / 2, outputs: dim, bias: false)
        conv2Gate = try file.scalar("decoder.conv2_gate.g")
        // One row per language, of which these files use the first.
        let languages = try file.shape("lang_dec.weight").first ?? 0
        guard languages > 0 else { throw TZFFile.LoadError.damaged }
        languageVector = Array(try file.values("lang_dec.weight", count: languages * dim)[..<dim])
        encoderProjection = try Linear(file, "joiner.encoder_proj", inputs: encoderDim)
        decoderProjection = try Linear(file, "joiner.decoder_proj", inputs: dim, outputs: encoderProjection.outDim)
        tokenOutput = try Linear(file, "joiner.output_linear", inputs: encoderProjection.outDim)
        durationOutput = try Linear(file, "joiner.duration_linear", inputs: encoderProjection.outDim)
        vocabulary = tokenOutput.outDim
        guard vocabulary <= shape[0], vocabulary <= pieces.count, vocabulary == file.settings["shared"],
              vocabulary >= Self.beam, durationOutput.outDim >= 2 else { throw TZFFile.LoadError.damaged }
    }

    /// "▁" starts a word; reserved tokens ("<unk>"…) are not text.
    func text(_ tokens: [Int]) -> String {
        tokens.filter { $0 != Self.endOfUtterance }.map { pieces[$0] }.filter { !$0.hasPrefix("<") }.joined()
            .replacingOccurrences(of: "▁", with: " ").trimmingCharacters(in: .whitespaces)
    }

    private struct Hypothesis {
        var tokens: [Int]
        var score: Float
    }

    /// Beam search over (token, duration) pairs: a hypothesis that emits a token of duration d goes on d frames later.
    func search(_ encoded: [Float], frames: Int) -> [Int] {
        guard frames > 0 else { return [] }
        let width = encoderProjection.outDim
        let projected = encoderProjection(encoded, rows: frames)
        var buckets = [[Hypothesis]](repeating: [], count: frames)
        var done: [Hypothesis] = []
        // The network sees only the last few tokens, so hypotheses that share them share its output.
        var contexts: [[Int]: [Float]] = [:]
        buckets[0] = [Hypothesis(tokens: [], score: 0)]

        for frame in 0..<frames {
            var current = buckets[frame]
            buckets[frame] = []
            for _ in 0...Self.maxZeroDurations where !current.isEmpty {
                current = Array(current.sorted { $0.score > $1.score }.prefix(Self.beam))
                var joint: [Float] = []
                for hypothesis in current {
                    let key = Array(hypothesis.tokens.suffix(context))
                    let output = contexts[key] ?? network(key)
                    contexts[key] = output
                    for i in 0..<width { joint.append(projected[frame * width + i] + output[i]) }
                }
                var count = Int32(joint.count)
                vvtanhf(&joint, joint, &count)
                let tokenScores = tokenOutput(joint, rows: current.count)
                let durationScores = durationOutput(joint, rows: current.count)

                var stay: [Hypothesis] = [] // zero-duration tokens: same frame, next round
                for (row, hypothesis) in current.enumerated() {
                    let tokens = Self.logSoftmax(tokenScores, row: row, width: vocabulary)
                    let durations = Self.logSoftmax(durationScores, row: row, width: durationOutput.outDim)
                    var candidates: [(score: Float, token: Int, duration: Int)] = []
                    for token in Self.best(tokens) {
                        for (duration, score) in durations.enumerated() where token != Self.blank || duration > 0 {
                            candidates.append((hypothesis.score + tokens[token] + score, token, duration))
                        }
                    }
                    for candidate in candidates.sorted(by: { $0.score > $1.score }).prefix(Self.beam) {
                        var next = hypothesis
                        next.score = candidate.score
                        if candidate.token != Self.blank { next.tokens.append(candidate.token) }
                        if candidate.duration == 0 {
                            Self.merge(next, into: &stay)
                        } else if frame + candidate.duration >= frames {
                            Self.merge(next, into: &done)
                        } else {
                            Self.merge(next, into: &buckets[frame + candidate.duration])
                        }
                    }
                }
                current = stay
            }
            for hypothesis in current { // still here after the last round
                if frame + 1 >= frames { Self.merge(hypothesis, into: &done) } else { Self.merge(hypothesis, into: &buckets[frame + 1]) }
            }
        }
        return done.max { $0.score < $1.score }?.tokens ?? []
    }

    /// Adds a hypothesis, joining probabilities with one that has the same text.
    private static func merge(_ hypothesis: Hypothesis, into list: inout [Hypothesis]) {
        if let i = list.firstIndex(where: { $0.tokens == hypothesis.tokens }) {
            let (high, low) = (max(list[i].score, hypothesis.score), min(list[i].score, hypothesis.score))
            list[i].score = high + log1p(exp(low - high))
        } else {
            list.append(hypothesis)
        }
    }

    private static func logSoftmax(_ x: [Float], row: Int, width: Int) -> [Float] {
        var out = Array(x[row * width..<(row + 1) * width])
        let n = vDSP_Length(width)
        var top: Float = 0
        vDSP_maxv(out, 1, &top, n)
        var shift = -top
        vDSP_vsadd(out, 1, &shift, &out, 1, n)
        var e = out
        var count = Int32(width)
        vvexpf(&e, e, &count)
        var sum: Float = 0
        vDSP_sve(e, 1, &sum, n)
        shift = -log(sum)
        vDSP_vsadd(out, 1, &shift, &out, 1, n)
        return out
    }

    /// Indices of the `beam` highest values, best first.
    private static func best(_ x: [Float]) -> [Int] {
        var top: [Int] = []
        for i in x.indices where top.count < beam || x[i] > x[top[top.count - 1]] {
            top.insert(i, at: top.firstIndex { x[i] > x[$0] } ?? top.count)
            if top.count > beam { top.removeLast() }
        }
        return top
    }

    /// The network's projected output after `recent` tokens (blanks before the start).
    private func network(_ recent: [Int]) -> [Float] {
        let tokens = [Int](repeating: Self.blank, count: context - recent.count) + recent
        // Grouped convolution over the embeddings, then ReLU: kernel2 × dim.
        var h = [Float](repeating: 0, count: kernel2 * dim)
        for t in 0..<kernel2 {
            for channel in 0..<dim {
                let group = channel / 4 * 4
                var sum: Float = 0
                for i in 0..<4 {
                    for k in 0..<kernel1 {
                        sum += conv1[(channel * 4 + i) * kernel1 + k] * embedding[tokens[t + k] * dim + group + i]
                    }
                }
                h[t * dim + channel] = max(sum, 0)
            }
        }
        // Depthwise convolution over what is left, then a gated projection added to the newest step.
        var mixed = conv2Bias
        for channel in 0..<dim {
            for t in 0..<kernel2 { mixed[channel] += conv2[channel * kernel2 + t] * h[t * dim + channel] }
        }
        let both = conv2In(mixed, rows: 1)
        let half = dim / 2
        var gate = Array(both[half...])
        NN.silu(&gate)
        var middle = [Float](repeating: 0, count: half)
        vDSP_vmul(both, 1, gate, 1, &middle, 1, vDSP_Length(half))
        var out = Array(h[(kernel2 - 1) * dim..<kernel2 * dim])
        NN.add(&out, conv2Out(middle, rows: 1), scale: conv2Gate)
        NN.add(&out, languageVector)
        return decoderProjection(out, rows: 1)
    }
}
