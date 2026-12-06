// Derived from freococo/myanmar_asr model.py and transcribe.py (Apache-2.0).
// Modified: ported to Swift on Accelerate. See Credits/ThirdPartyNotices.md.
import Accelerate
import Foundation

/// Native port of freococo/myanmar_asr: a 12-layer Conformer encoder with a CTC head,
/// run on the CPU with Accelerate. Loads the original model.safetensors, vocab.json and cmvn.json.
nonisolated final class ConformerCTC: SpeechEngine, @unchecked Sendable {
    static let files = ["model.safetensors", "vocab.json", "cmvn.json"]

    private let mel = MelSpectrogram()
    private let cmvnMean: [Float]
    private let cmvnScale: [Float]
    private let vocab: [Int: String]

    private let conv0: Conv2d
    private let conv1: Conv2d
    private let proj: Linear
    private let blocks: [ConformerBlock]
    private let encNorm: LayerNorm
    private let ctc: Linear

    init(directory: URL) throws {
        let st = try SafeTensors(url: directory.appendingPathComponent("model.safetensors"))

        let cmvnData = try Data(contentsOf: directory.appendingPathComponent("cmvn.json"))
        let cmvn = try JSONDecoder().decode([String: [Float]].self, from: cmvnData)
        cmvnMean = cmvn["mean"] ?? []
        cmvnScale = (cmvn["std"] ?? []).map { 1 / ($0 + 1e-9) }

        let vocabData = try Data(contentsOf: directory.appendingPathComponent("vocab.json"))
        let tokens = try JSONDecoder().decode([String: Int].self, from: vocabData)
        vocab = Dictionary(tokens.map { ($1, $0) }, uniquingKeysWith: { a, _ in a })

        conv0 = try Conv2d(st, "frontend.conv.0")
        conv1 = try Conv2d(st, "frontend.conv.2")
        // The PyTorch model flattens (channel, freq); our conv output is (freq, channel),
        // so reorder the projection's input columns once here.
        proj = try Linear(st, "frontend.proj", permuteInput: { i in
            let f = i / 64, c = i % 64
            return c * 20 + f
        })
        blocks = try (0..<12).map { try ConformerBlock(st, "blocks.\($0)") }
        encNorm = try LayerNorm(st, "enc_norm")
        ctc = try Linear(st, "ctc_fc")
    }

    /// Transcribes 16 kHz mono samples to Burmese text.
    func transcribe(_ samples: [Float]) -> String {
        guard samples.count >= MelSpectrogram.sampleRate / 2 else { return "" }
        // A little trailing silence lets the model finish the last syllable of an abrupt ending.
        let samples = samples + [Float](repeating: 0, count: MelSpectrogram.sampleRate / 5)

        // Features: log-mel, then per-bin mean/variance normalisation.
        var (frames, x) = mel(samples)
        let nMels = MelSpectrogram.nMels
        x.withUnsafeMutableBufferPointer { p in
            for t in 0..<frames {
                let row = p.baseAddress! + t * nMels
                vDSP_vsub(cmvnMean, 1, row, 1, row, 1, vDSP_Length(nMels))
                vDSP_vmul(row, 1, cmvnScale, 1, row, 1, vDSP_Length(nMels))
            }
        }

        // Two stride-2 convolutions: time / 4, 80 mels → 20.
        var (t1, f1) = (0, 0), (t2, f2) = (0, 0)
        var h = conv0(x, channels: 1, time: frames, freq: nMels, outTime: &t1, outFreq: &f1)
        NN.relu(&h)
        h = conv1(h, channels: 32, time: t1, freq: f1, outTime: &t2, outFreq: &f2)
        NN.relu(&h)
        var enc = proj(h, rows: t2)

        let rope = RoPE(length: t2)
        for block in blocks { enc = block(enc, rows: t2, rope: rope) }
        enc = encNorm(enc, rows: t2)
        let logits = ctc(enc, rows: t2)

        // Greedy CTC: best id per frame, collapse repeats, drop blank (0).
        var text = ""
        var previous = -1
        logits.withUnsafeBufferPointer { p in
            for t in 0..<t2 {
                var best: Float = 0
                var index: vDSP_Length = 0
                vDSP_maxvi(p.baseAddress! + t * ctc.outDim, 1, &best, &index, vDSP_Length(ctc.outDim))
                let id = Int(index)
                if id != previous, id != 0, let token = vocab[id] { text += token }
                previous = id
            }
        }
        // The model emits syllables separated by spaces; written Burmese has none.
        return text.replacingOccurrences(of: " ", with: "")
    }
}

// MARK: - Layers

nonisolated enum NN {
    static func relu(_ x: inout [Float]) {
        var zero: Float = 0
        vDSP_vthr(x, 1, &zero, &x, 1, vDSP_Length(x.count))
    }

    static func sigmoid(_ x: [Float]) -> [Float] {
        var e = [Float](repeating: 0, count: x.count)
        vDSP_vneg(x, 1, &e, 1, vDSP_Length(x.count))
        var n = Int32(x.count)
        vvexpf(&e, e, &n)
        var one: Float = 1
        vDSP_vsadd(e, 1, &one, &e, 1, vDSP_Length(x.count))
        var out = [Float](repeating: 0, count: x.count)
        vvrecf(&out, e, &n)
        return out
    }

    static func silu(_ x: inout [Float]) {
        let s = sigmoid(x)
        vDSP_vmul(x, 1, s, 1, &x, 1, vDSP_Length(x.count))
    }

    static func add(_ x: inout [Float], _ y: [Float], scale: Float = 1) {
        var s = scale
        vDSP_vsma(y, 1, &s, x, 1, &x, 1, vDSP_Length(x.count))
    }

    /// Row-major C = A (m × k) · B (k × n).
    static func matmul(_ a: UnsafePointer<Float>, _ b: UnsafePointer<Float>, m: Int, n: Int, k: Int) -> [Float] {
        var c = [Float](repeating: 0, count: m * n)
        vDSP_mmul(a, 1, b, 1, &c, 1, vDSP_Length(m), vDSP_Length(n), vDSP_Length(k))
        return c
    }

    /// Transposes a row-major (rows × cols) matrix.
    static func transpose(_ a: [Float], rows: Int, cols: Int) -> [Float] {
        var out = [Float](repeating: 0, count: a.count)
        vDSP_mtrans(a, 1, &out, 1, vDSP_Length(cols), vDSP_Length(rows))
        return out
    }
}

nonisolated struct Linear {
    let weightT: [Float] // in × out
    let bias: [Float]
    let inDim: Int
    let outDim: Int

    init(_ st: SafeTensors, _ name: String, permuteInput: ((Int) -> Int)? = nil) throws {
        let w = try st.tensor(name + ".weight") // out × in (× 1 for pointwise convs)
        outDim = w.shape[0]
        inDim = w.values.count / outDim
        var values = w.values
        if let permuteInput {
            for o in 0..<outDim {
                for i in 0..<inDim { values[o * inDim + i] = w.values[o * inDim + permuteInput(i)] }
            }
        }
        weightT = NN.transpose(values, rows: outDim, cols: inDim)
        bias = try st.values(name + ".bias")
    }

    func callAsFunction(_ x: [Float], rows: Int) -> [Float] {
        var y = x.withUnsafeBufferPointer { NN.matmul($0.baseAddress!, weightT, m: rows, n: outDim, k: inDim) }
        y.withUnsafeMutableBufferPointer { p in
            for r in 0..<rows {
                let row = p.baseAddress! + r * outDim
                vDSP_vadd(row, 1, bias, 1, row, 1, vDSP_Length(outDim))
            }
        }
        return y
    }
}

nonisolated struct LayerNorm {
    let gamma: [Float]
    let beta: [Float]

    init(_ st: SafeTensors, _ name: String) throws {
        gamma = try st.values(name + ".weight")
        beta = try st.values(name + ".bias")
    }

    func callAsFunction(_ x: [Float], rows: Int) -> [Float] {
        let dim = gamma.count
        var y = x
        y.withUnsafeMutableBufferPointer { p in
            for r in 0..<rows {
                let row = p.baseAddress! + r * dim
                var mean: Float = 0, meanSquare: Float = 0
                vDSP_meanv(row, 1, &mean, vDSP_Length(dim))
                vDSP_measqv(row, 1, &meanSquare, vDSP_Length(dim))
                var scale = 1 / sqrt(max(meanSquare - mean * mean, 0) + 1e-5)
                var shift = -mean * scale
                vDSP_vsmsa(row, 1, &scale, &shift, row, 1, vDSP_Length(dim))
                vDSP_vma(row, 1, gamma, 1, beta, 1, row, 1, vDSP_Length(dim))
            }
        }
        return y
    }
}

/// 3×3, stride 2, padding 1 convolution, done as im2col + matrix multiply.
/// Activations are laid out (time, freq, channel).
nonisolated struct Conv2d {
    let weightT: [Float] // (in·9) × out
    let bias: [Float]
    let outChannels: Int

    init(_ st: SafeTensors, _ name: String) throws {
        let w = try st.tensor(name + ".weight") // out × in × 3 × 3
        outChannels = w.shape[0]
        weightT = NN.transpose(w.values, rows: outChannels, cols: w.values.count / outChannels)
        bias = try st.values(name + ".bias")
    }

    func callAsFunction(_ x: [Float], channels: Int, time: Int, freq: Int,
                        outTime: inout Int, outFreq: inout Int) -> [Float] {
        let ot = (time + 1) / 2, of = (freq + 1) / 2
        let patch = channels * 9
        var cols = [Float](repeating: 0, count: ot * of * patch)
        x.withUnsafeBufferPointer { src in
            cols.withUnsafeMutableBufferPointer { dst in
                for t in 0..<ot {
                    for f in 0..<of {
                        let base = (t * of + f) * patch
                        for i in 0..<3 {
                            let ti = 2 * t + i - 1
                            guard ti >= 0, ti < time else { continue }
                            for j in 0..<3 {
                                let fj = 2 * f + j - 1
                                guard fj >= 0, fj < freq else { continue }
                                let s = (ti * freq + fj) * channels
                                for c in 0..<channels { dst[base + c * 9 + i * 3 + j] = src[s + c] }
                            }
                        }
                    }
                }
            }
        }
        var y = cols.withUnsafeBufferPointer {
            NN.matmul($0.baseAddress!, weightT, m: ot * of, n: outChannels, k: patch)
        }
        y.withUnsafeMutableBufferPointer { p in
            for r in 0..<(ot * of) {
                let row = p.baseAddress! + r * outChannels
                vDSP_vadd(row, 1, bias, 1, row, 1, vDSP_Length(outChannels))
            }
        }
        outTime = ot
        outFreq = of
        return y
    }
}

/// Rotary position tables for head size 64.
nonisolated struct RoPE {
    static let half = 32
    let cos: [Float] // length × 32
    let sin: [Float]

    init(length: Int) {
        var c = [Float](repeating: 0, count: length * Self.half)
        var s = c
        for i in 0..<Self.half {
            let inv = Float(1 / pow(10_000, Double(2 * i) / Double(2 * Self.half)))
            for t in 0..<length {
                let angle = Float(t) * inv
                c[t * Self.half + i] = Foundation.cos(angle)
                s[t * Self.half + i] = Foundation.sin(angle)
            }
        }
        cos = c
        sin = s
    }

    /// Rotates a (length × 64) head in place.
    func apply(_ x: inout [Float], length: Int) {
        for t in 0..<length {
            for i in 0..<Self.half {
                let a = x[t * 64 + i], b = x[t * 64 + i + Self.half]
                let c = cos[t * Self.half + i], s = sin[t * Self.half + i]
                x[t * 64 + i] = a * c - b * s
                x[t * 64 + i + Self.half] = b * c + a * s
            }
        }
    }
}

nonisolated struct ConformerBlock {
    static let dim = 256, heads = 4, headDim = 64, kernel = 31

    let ff1a: Linear, ff1b: Linear, ff2a: Linear, ff2b: Linear
    let normFF1: LayerNorm, normFF2: LayerNorm, normAttn: LayerNorm, normConv: LayerNorm, normOut: LayerNorm
    let qkv: Linear, attnOut: Linear
    let pw1: Linear, pw2: Linear, convNorm: LayerNorm
    let dwWeight: [Float] // kernel × channels
    let dwBias: [Float]

    init(_ st: SafeTensors, _ p: String) throws {
        ff1a = try Linear(st, "\(p).ff1.fc1"); ff1b = try Linear(st, "\(p).ff1.fc2")
        ff2a = try Linear(st, "\(p).ff2.fc1"); ff2b = try Linear(st, "\(p).ff2.fc2")
        normFF1 = try LayerNorm(st, "\(p).norm_ff1"); normFF2 = try LayerNorm(st, "\(p).norm_ff2")
        normAttn = try LayerNorm(st, "\(p).norm_attn"); normConv = try LayerNorm(st, "\(p).norm_conv")
        normOut = try LayerNorm(st, "\(p).norm_out")
        qkv = try Linear(st, "\(p).attn.qkv"); attnOut = try Linear(st, "\(p).attn.out")
        pw1 = try Linear(st, "\(p).conv.pw1"); pw2 = try Linear(st, "\(p).conv.pw2")
        convNorm = try LayerNorm(st, "\(p).conv.norm")
        dwWeight = NN.transpose(try st.values("\(p).conv.dw.weight"), rows: Self.dim, cols: Self.kernel)
        dwBias = try st.values("\(p).conv.dw.bias")
    }

    func callAsFunction(_ input: [Float], rows: Int, rope: RoPE) -> [Float] {
        var x = input
        NN.add(&x, feedForward(normFF1(x, rows: rows), ff1a, ff1b, rows: rows), scale: 0.5)
        NN.add(&x, attention(normAttn(x, rows: rows), rows: rows, rope: rope))
        NN.add(&x, convolution(normConv(x, rows: rows), rows: rows))
        NN.add(&x, feedForward(normFF2(x, rows: rows), ff2a, ff2b, rows: rows), scale: 0.5)
        return normOut(x, rows: rows)
    }

    private func feedForward(_ x: [Float], _ a: Linear, _ b: Linear, rows: Int) -> [Float] {
        var h = a(x, rows: rows)
        NN.silu(&h)
        return b(h, rows: rows)
    }

    private func attention(_ x: [Float], rows t: Int, rope: RoPE) -> [Float] {
        let d = Self.dim, hd = Self.headDim
        let packed = qkv(x, rows: t) // t × (3 · 256), laid out (which, head, dim)
        var merged = [Float](repeating: 0, count: t * d)
        let scale = 1 / Float(hd).squareRoot()

        for h in 0..<Self.heads {
            var q = [Float](repeating: 0, count: t * hd), k = q, v = q
            for row in 0..<t {
                for i in 0..<hd {
                    q[row * hd + i] = packed[row * 3 * d + h * hd + i]
                    k[row * hd + i] = packed[row * 3 * d + d + h * hd + i]
                    v[row * hd + i] = packed[row * 3 * d + 2 * d + h * hd + i]
                }
            }
            rope.apply(&q, length: t)
            rope.apply(&k, length: t)

            let kT = NN.transpose(k, rows: t, cols: hd)
            var scores = q.withUnsafeBufferPointer { NN.matmul($0.baseAddress!, kT, m: t, n: t, k: hd) }
            scores.withUnsafeMutableBufferPointer { p in
                for r in 0..<t {
                    let row = p.baseAddress! + r * t
                    var s = scale
                    vDSP_vsmul(row, 1, &s, row, 1, vDSP_Length(t))
                    var maxValue: Float = 0
                    vDSP_maxv(row, 1, &maxValue, vDSP_Length(t))
                    var negMax = -maxValue
                    vDSP_vsadd(row, 1, &negMax, row, 1, vDSP_Length(t))
                    var n = Int32(t)
                    vvexpf(row, row, &n)
                    var sum: Float = 0
                    vDSP_sve(row, 1, &sum, vDSP_Length(t))
                    var inv = 1 / sum
                    vDSP_vsmul(row, 1, &inv, row, 1, vDSP_Length(t))
                }
            }
            let out = scores.withUnsafeBufferPointer { NN.matmul($0.baseAddress!, v, m: t, n: hd, k: t) }
            for row in 0..<t {
                for i in 0..<hd { merged[row * d + h * hd + i] = out[row * hd + i] }
            }
        }
        return attnOut(merged, rows: t)
    }

    private func convolution(_ x: [Float], rows t: Int) -> [Float] {
        let d = Self.dim, pad = Self.kernel / 2
        // Pointwise conv to 2·d channels, then GLU: first half × sigmoid(second half).
        let wide = pw1(x, rows: t)
        var a = [Float](repeating: 0, count: t * d), b = a
        for row in 0..<t {
            for c in 0..<d {
                a[row * d + c] = wide[row * 2 * d + c]
                b[row * d + c] = wide[row * 2 * d + d + c]
            }
        }
        let gate = NN.sigmoid(b)
        vDSP_vmul(a, 1, gate, 1, &a, 1, vDSP_Length(a.count))

        // Depthwise conv over time, kernel 31, same padding.
        var y = [Float](repeating: 0, count: t * d)
        a.withUnsafeBufferPointer { src in
            y.withUnsafeMutableBufferPointer { dst in
                dwWeight.withUnsafeBufferPointer { w in
                    for row in 0..<t {
                        let out = dst.baseAddress! + row * d
                        out.update(from: dwBias, count: d)
                        for k in 0..<Self.kernel {
                            let s = row + k - pad
                            guard s >= 0, s < t else { continue }
                            vDSP_vma(src.baseAddress! + s * d, 1, w.baseAddress! + k * d, 1, out, 1, out, 1, vDSP_Length(d))
                        }
                    }
                }
            }
        }
        var h = convNorm(y, rows: t)
        NN.silu(&h)
        return pw2(h, rows: t)
    }
}
