// Derived from tinyasr src/fbank.rs and src/zapformer.rs (GPL-3.0-or-later, https://github.com/dkaraush/tinyasr).
// Modified: ported to Swift on Accelerate, full-context pass only. See Credits/ThirdPartyNotices.md.
import Accelerate
import Foundation

extension Linear {
    /// `name`.weight (out × in) and, unless `bias` is false, `name`.bias.
    nonisolated init(_ file: TZFFile, _ name: String, inputs: Int, outputs: Int? = nil, bias hasBias: Bool = true,
                     permuteInput: ((Int) -> Int)? = nil) throws {
        let rows = try file.shape(name + ".weight").first ?? 0
        guard rows > 0, outputs == nil || outputs == rows else { throw TZFFile.LoadError.damaged }
        let stored = try file.values(name + ".weight", count: rows * inputs)
        var weight = stored
        if let permuteInput {
            for o in 0..<rows {
                for i in 0..<inputs { weight[o * inputs + i] = stored[o * inputs + permuteInput(i)] }
            }
        }
        self.init(weight: weight, outputs: rows,
                  bias: hasBias ? try file.values(name + ".bias", count: rows) : [Float](repeating: 0, count: rows))
    }

    /// From an out × in matrix.
    nonisolated init(weight: [Float], outputs: Int, bias: [Float]) {
        outDim = outputs
        inDim = weight.count / outputs
        weightT = NN.transpose(weight, rows: outputs, cols: inDim)
        self.bias = bias
    }
}

/// Kaldi log-mel filterbank as tinyasr computes it: 25 ms Povey windows every 10 ms centred on each hop
/// (`snip_edges = false`, mirrored edges), 512-point power spectrum, 80 bins between 20 and 7600 Hz.
nonisolated struct TinyFbank {
    static let bins = 80
    private static let length = 400, shift = 160, fft = 512, freqs = 256

    private let cosBasis: [Float] // 400 × 256, window folded in
    private let sinBasis: [Float]
    private let filterbank: [Float] // 256 × 80

    init() {
        let n = Self.length, f = Self.freqs
        var cosB = [Float](repeating: 0, count: n * f), sinB = cosB
        for i in 0..<n {
            let w = pow(0.5 - 0.5 * cos(2 * Double.pi * Double(i) / Double(n - 1)), 0.85)
            for k in 0..<f {
                let angle = 2 * Double.pi * Double(i * k % Self.fft) / Double(Self.fft)
                cosB[i * f + k] = Float(w * cos(angle))
                sinB[i * f + k] = Float(w * sin(angle))
            }
        }
        cosBasis = cosB
        sinBasis = sinB

        func mel(_ hz: Double) -> Double { 1127 * log(1 + hz / 700) }
        let low = mel(20), delta = (mel(7600) - low) / Double(Self.bins + 1)
        var fb = [Float](repeating: 0, count: f * Self.bins)
        for b in 0..<Self.bins {
            let left = low + Double(b) * delta, center = left + delta, right = center + delta
            for i in 0..<f {
                let m = mel(Double(i) * 16_000 / Double(Self.fft))
                guard m > left, m < right else { continue }
                fb[i * Self.bins + b] = Float(m <= center ? (m - left) / delta : (right - m) / delta)
            }
        }
        filterbank = fb
    }

    /// Returns (frames, features), features being frames × 80.
    func callAsFunction(_ samples: [Float]) -> (frames: Int, features: [Float]) {
        let n = Self.length, f = Self.freqs, count = samples.count
        let frames = (count + Self.shift / 2) / Self.shift
        guard frames > 0 else { return (0, []) }

        var windows = [Float](repeating: 0, count: frames * n)
        samples.withUnsafeBufferPointer { src in
            windows.withUnsafeMutableBufferPointer { dst in
                for t in 0..<frames {
                    let w = dst.baseAddress! + t * n
                    let start = t * Self.shift + Self.shift / 2 - n / 2
                    if start >= 0, start + n <= count {
                        w.update(from: src.baseAddress! + start, count: n)
                    } else {
                        for j in 0..<n {
                            var s = start + j
                            while s < 0 || s >= count { s = s < 0 ? -s - 1 : 2 * count - 1 - s }
                            w[j] = src[s]
                        }
                    }
                    var mean: Float = 0
                    vDSP_meanv(w, 1, &mean, vDSP_Length(n))
                    var offset = -mean
                    vDSP_vsadd(w, 1, &offset, w, 1, vDSP_Length(n))
                    for j in stride(from: n - 1, to: 0, by: -1) { w[j] -= 0.97 * w[j - 1] }
                    w[0] -= 0.97 * w[0]
                }
            }
        }
        let re = NN.matmul(windows, cosBasis, m: frames, n: f, k: n)
        let im = NN.matmul(windows, sinBasis, m: frames, n: f, k: n)
        var power = [Float](repeating: 0, count: frames * f)
        vDSP_vmma(re, 1, re, 1, im, 1, im, 1, &power, 1, vDSP_Length(power.count))
        var out = NN.matmul(power, filterbank, m: frames, n: Self.bins, k: f)
        var floor = Float.ulpOfOne
        vDSP_vthr(out, 1, &floor, &out, 1, vDSP_Length(out.count))
        var total = Int32(out.count)
        vvlogf(&out, out, &total)
        return (frames, out)
    }
}

/// TinyASR's Zapformer encoder, run over a whole utterance: a convolutional front end (50 frames a second), then
/// stacks of attention/convolution layers at several time resolutions, giving 25 frames a second.
nonisolated struct TinyEncoder {
    let outputDim: Int
    private let embed: ZapEmbed
    private let languageVector: [Float]
    private let stacks: [ZapStack]
    private let outNorm: ZapRMSNorm
    private let baseDim: Int
    private let maxDownsampling: Int
    private let outputDownsampling: Int

    init(_ file: TZFFile) throws {
        let dim0 = try file.setting("encoder_dim.0", in: 4...4096)
        baseDim = dim0
        outputDownsampling = try file.setting("output_downsampling_factor", in: 1...16)
        outputDim = dim0 * outputDownsampling
        stacks = try (0..<file.setting("n_stacks", in: 1...16)).map { try ZapStack(file, index: $0, baseDim: dim0) }
        maxDownsampling = stacks.map(\.downsampling).max() ?? 1
        guard maxDownsampling % outputDownsampling == 0 else { throw TZFFile.LoadError.damaged }
        outNorm = try ZapRMSNorm(file, "encoder.out_norm")
        embed = try ZapEmbed(file, outputs: dim0)
        // One row per language, of which these files use the first.
        let languages = try file.shape("lang_embed.weight").first ?? 0
        guard languages > 0 else { throw TZFFile.LoadError.damaged }
        languageVector = Array(try file.values("lang_embed.weight", count: languages * dim0)[..<dim0])
    }

    /// Features (frames × 80) → (frames, frames × `outputDim`).
    func callAsFunction(_ features: [Float], frames: Int) -> (frames: Int, output: [Float]) {
        guard frames >= 9 else { return (0, []) }
        var (x, t) = embed(features, frames: frames)
        let d = baseDim
        for row in 0..<t {
            for c in 0..<d { x[row * d + c] += languageVector[c] }
        }
        // Repeat the last frame up to a multiple of the coarsest resolution.
        let padded = (t + maxDownsampling - 1) / maxDownsampling * maxDownsampling
        let last = Array(x[(t - 1) * d..<t * d])
        for _ in t..<padded { x += last }

        for stack in stacks { stack.add(to: &x, frames: padded) }

        let outFrames = (t + outputDownsampling - 1) / outputDownsampling
        x.removeLast(x.count - outFrames * outputDim)
        outNorm.apply(&x, dim: outputDim)
        return (outFrames, x)
    }
}

// MARK: - Layers

/// Swash(x) = 0.25 · softplus(4x − 1) − 0.08x − 0.0783.
nonisolated private func swash(_ x: inout [Float]) {
    let n = vDSP_Length(x.count)
    var four: Float = 4, minusOne: Float = -1, zero: Float = 0
    var y = [Float](repeating: 0, count: x.count), e = y
    vDSP_vsmsa(x, 1, &four, &minusOne, &y, 1, n)
    vDSP_vnabs(y, 1, &e, 1, n)
    var count = Int32(x.count)
    vvexpf(&e, e, &count)
    vvlog1pf(&e, e, &count)
    vDSP_vthr(y, 1, &zero, &y, 1, n)
    vDSP_vadd(y, 1, e, 1, &y, 1, n) // softplus
    var quarter: Float = 0.25, slope: Float = -0.08, shift: Float = -0.078_315_42
    vDSP_vsmsma(y, 1, &quarter, x, 1, &slope, &x, 1, n)
    vDSP_vsadd(x, 1, &shift, &x, 1, n)
}

nonisolated private func scale(_ x: inout [Float], by factor: Float) {
    var factor = factor
    vDSP_vsmul(x, 1, &factor, &x, 1, vDSP_Length(x.count))
}

/// Copies `width` columns from `column` of a (rows × stride) matrix.
nonisolated private func columns(_ x: [Float], rows: Int, stride: Int, from column: Int, width: Int) -> [Float] {
    var out = [Float](repeating: 0, count: rows * width)
    x.withUnsafeBufferPointer { src in
        out.withUnsafeMutableBufferPointer { dst in
            for r in 0..<rows { (dst.baseAddress! + r * width).update(from: src.baseAddress! + r * stride + column, count: width) }
        }
    }
    return out
}

/// Mean of rows 0...t for every t, times per-channel weights.
nonisolated private func causalMean(_ x: [Float], rows: Int, weights: [Float]) -> [Float] {
    let d = weights.count, n = vDSP_Length(weights.count)
    var out = [Float](repeating: 0, count: x.count)
    var sum = [Float](repeating: 0, count: d)
    x.withUnsafeBufferPointer { src in
        out.withUnsafeMutableBufferPointer { dst in
            for t in 0..<rows {
                vDSP_vadd(sum, 1, src.baseAddress! + t * d, 1, &sum, 1, n)
                let row = dst.baseAddress! + t * d
                vDSP_vmul(sum, 1, weights, 1, row, 1, n)
                var inverse = 1 / Float(t + 1)
                vDSP_vsmul(row, 1, &inverse, row, 1, n)
            }
        }
    }
    return out
}

nonisolated private struct ZapRMSNorm {
    let scale: Float
    let floor: Float

    init(_ file: TZFFile, _ name: String) throws {
        scale = try file.scalar(name + ".scale")
        let eps = try file.scalar(name + ".eps")
        floor = max(eps * eps, 1e-12)
    }

    func apply(_ x: inout [Float], dim: Int) {
        x.withUnsafeMutableBufferPointer { p in
            for start in stride(from: 0, to: p.count, by: dim) {
                let row = p.baseAddress! + start
                var meanSquare: Float = 0
                vDSP_measqv(row, 1, &meanSquare, vDSP_Length(dim))
                var factor = scale / (meanSquare + floor).squareRoot()
                vDSP_vsmul(row, 1, &factor, row, 1, vDSP_Length(dim))
            }
        }
    }
}

/// Scales each frame by the RMS of everything up to it, starting from a learned "ballast" of past frames.
nonisolated private struct ZapSequenceNorm {
    let scale: Float, offset: Float, ballastFrames: Float, ballastSum: Float

    init(_ file: TZFFile, _ name: String) throws {
        scale = try file.scalar(name + ".scale")
        offset = try file.scalar(name + ".offset")
        let rms = try file.scalar(name + ".ballast_rms")
        ballastFrames = 100 * abs(try file.scalar(name + ".ballast_frames"))
        ballastSum = ballastFrames * rms * rms
    }

    func apply(_ x: inout [Float], dim: Int) {
        x.withUnsafeMutableBufferPointer { p in
            var sum = ballastSum
            for t in 0..<(p.count / dim) {
                let row = p.baseAddress! + t * dim
                var meanSquare: Float = 0
                vDSP_measqv(row, 1, &meanSquare, vDSP_Length(dim))
                sum += meanSquare
                var factor = scale * ((ballastFrames + Float(t + 1)) / max(sum, 1e-12)).squareRoot() + offset
                vDSP_vsmul(row, 1, &factor, row, 1, vDSP_Length(dim))
            }
        }
    }
}

/// Three 3×3 convolutions and a ConvNeXt block. Activations are laid out (time, freq, channel).
nonisolated private struct ZapEmbed {
    private static let freqs = 19, channels = 128
    let conv0: Linear, conv1: Linear, conv2: Linear
    let depthwise: [Float] // 49 × channels
    let depthwiseBias: [Float]
    let pointwise1: Linear, pointwise2: Linear, out: Linear

    init(_ file: TZFFile, outputs: Int) throws {
        let c = Self.channels, f = Self.freqs
        conv0 = try Linear(file, "encoder_embed.conv.0", inputs: 9, outputs: 16)
        conv1 = try Linear(file, "encoder_embed.conv.3", inputs: 16 * 9, outputs: 64)
        conv2 = try Linear(file, "encoder_embed.conv.5", inputs: 64 * 9, outputs: c)
        depthwise = NN.transpose(try file.values("encoder_embed.convnext.depthwise_conv.weight", count: c * 49), rows: c, cols: 49)
        depthwiseBias = try file.values("encoder_embed.convnext.depthwise_conv.bias", count: c)
        pointwise1 = try Linear(file, "encoder_embed.convnext.pointwise_conv1", inputs: c)
        pointwise2 = try Linear(file, "encoder_embed.convnext.pointwise_conv2", inputs: pointwise1.outDim, outputs: c)
        // PyTorch flattens (channel, freq); our rows are (freq, channel).
        out = try Linear(file, "encoder_embed.out", inputs: f * c, outputs: outputs) { i in i % c * f + i / c }
    }

    func callAsFunction(_ features: [Float], frames: Int) -> ([Float], Int) {
        let (x0, t0, f0) = conv(features, time: frames, freq: TinyFbank.bins, channels: 1, conv0, strideT: 1, strideF: 1, padF: 1)
        let (x1, t1, f1) = conv(x0, time: t0, freq: f0, channels: 16, conv1, strideT: 2, strideF: 2, padF: 0)
        let (x, t, _) = conv(x1, time: t1, freq: f1, channels: 64, conv2, strideT: 1, strideF: 2, padF: 0)

        let c = Self.channels, f = Self.freqs
        var y = [Float](repeating: 0, count: t * f * c)
        x.withUnsafeBufferPointer { src in
            depthwise.withUnsafeBufferPointer { w in
                y.withUnsafeMutableBufferPointer { dst in
                    nonisolated(unsafe) let (src, w, dst) = (src.baseAddress!, w.baseAddress!, dst.baseAddress!)
                    DispatchQueue.concurrentPerform(iterations: t) { row in
                        for col in 0..<f {
                            let o = dst + (row * f + col) * c
                            o.update(from: depthwiseBias, count: c)
                            for dt in max(0, 3 - row)..<min(7, t + 3 - row) {
                                for df in max(0, 3 - col)..<min(7, f + 3 - col) {
                                    let s = src + ((row + dt - 3) * f + col + df - 3) * c
                                    vDSP_vma(s, 1, w + (dt * 7 + df) * c, 1, o, 1, o, 1, vDSP_Length(c))
                                }
                            }
                        }
                    }
                }
            }
        }
        var h = pointwise1(y, rows: t * f)
        swash(&h)
        h = pointwise2(h, rows: t * f)
        NN.add(&h, x)
        var output = out(h, rows: t)
        scale(&output, by: 0.15)
        return (output, t)
    }

    /// 3×3 convolution without time padding, then Swash, done as im2col + matrix multiply.
    private func conv(_ x: [Float], time: Int, freq: Int, channels: Int, _ layer: Linear,
                      strideT: Int, strideF: Int, padF: Int) -> ([Float], Int, Int) {
        let outT = (time - 3) / strideT + 1, outF = (freq + 2 * padF - 3) / strideF + 1
        let patch = channels * 9
        var cols = [Float](repeating: 0, count: outT * outF * patch)
        x.withUnsafeBufferPointer { src in
            cols.withUnsafeMutableBufferPointer { dst in
                for t in 0..<outT {
                    for f in 0..<outF {
                        let o = dst.baseAddress! + (t * outF + f) * patch
                        for a in 0..<3 {
                            for b in 0..<3 {
                                let column = f * strideF + b - padF
                                guard column >= 0, column < freq else { continue }
                                let s = src.baseAddress! + ((t * strideT + a) * freq + column) * channels
                                for c in 0..<channels { o[c * 9 + a * 3 + b] = s[c] }
                            }
                        }
                    }
                }
            }
        }
        var y = layer(cols, rows: outT * outF)
        swash(&y)
        return (y, outT, outF)
    }
}

/// Fourier transform of triangular bumps over relative time lags −(t−1)...(t−1): the relative position encoding.
nonisolated private enum ZapPositions {
    static let freqs = 64

    /// (2 · freqs) × (2t − 1), real parts first.
    static func basisT(_ t: Int) -> [Float] {
        let low = 0.001, start = log(low), end = log(1 + low), n = freqs
        var f = [Double](repeating: 0, count: n)
        for k in 1..<n { f[k] = .pi * (exp(start + (end - start) * Double(k) / Double(n - 1)) - low) }
        let lags = 2 * t - 1, zero = t - 1
        var out = [Float](repeating: 0, count: 2 * n * lags)
        for k in 0..<n {
            let left = k == 0 ? f[1] - f[0] : f[k] - f[k - 1]
            let right = k + 1 == n ? f[n - 1] - f[n - 2] : f[k + 1] - f[k]
            let norm = 2 / (left + right)
            out[k * lags + zero] = 1
            for d in 1..<max(t, 1) {
                let lag = Double(d), square = lag * lag
                let (a, r, l) = (f[k] * lag, (f[k] - right) * lag, (f[k] + left) * lag)
                let re = Float(((cos(a) - cos(r)) / (right * square) + (cos(a) - cos(l)) / (left * square)) * norm)
                let im = Float(((sin(a) - sin(r)) / (right * square) + (sin(a) - sin(l)) / (left * square)) * norm)
                out[k * lags + zero + d] = re
                out[k * lags + zero - d] = re
                out[(n + k) * lags + zero + d] = im
                out[(n + k) * lags + zero - d] = -im
            }
        }
        return out
    }
}

nonisolated private struct ZapFeedForward {
    let input: Linear, output: Linear

    init(_ file: TZFFile, _ name: String, dim: Int) throws {
        input = try Linear(file, name + ".in_proj", inputs: dim)
        output = try Linear(file, name + ".out_proj", inputs: input.outDim, outputs: dim)
    }

    func callAsFunction(_ x: [Float], rows: Int) -> [Float] {
        var h = input(x, rows: rows)
        NN.silu(&h)
        return output(h, rows: rows)
    }
}

/// Gated causal depthwise convolution plus a running mean.
nonisolated private struct ZapConvolution {
    let input: Linear, output: Linear
    let depthwise: [Float] // kernel × dim
    let meanWeights: [Float]
    let dim: Int, kernel: Int

    init(_ file: TZFFile, _ name: String, dim: Int, kernel: Int) throws {
        self.dim = dim
        self.kernel = kernel
        input = try Linear(file, name + ".in_proj", inputs: dim, outputs: 2 * dim)
        output = try Linear(file, name + ".out_proj", inputs: dim, outputs: dim)
        depthwise = NN.transpose(try file.values(name + ".depthwise_conv.weight", count: dim * kernel), rows: dim, cols: kernel)
        meanWeights = try file.values(name + ".weighted_mean.weights", count: dim)
    }

    func callAsFunction(_ x: [Float], rows: Int) -> [Float] {
        var scaled = x
        scale(&scaled, by: 3)
        let both = input(scaled, rows: rows)
        let signal = columns(both, rows: rows, stride: 2 * dim, from: 0, width: dim)
        let gate = NN.sigmoid(columns(both, rows: rows, stride: 2 * dim, from: dim, width: dim))
        var h = causalMean(signal, rows: rows, weights: meanWeights)
        signal.withUnsafeBufferPointer { src in
            depthwise.withUnsafeBufferPointer { w in
                h.withUnsafeMutableBufferPointer { dst in
                    for t in 0..<rows {
                        let o = dst.baseAddress! + t * dim
                        for k in max(0, kernel - 1 - t)..<kernel {
                            vDSP_vma(src.baseAddress! + (t + k - kernel + 1) * dim, 1, w.baseAddress! + k * dim, 1,
                                     o, 1, o, 1, vDSP_Length(dim))
                        }
                    }
                }
            }
        }
        vDSP_vmul(h, 1, gate, 1, &h, 1, vDSP_Length(h.count))
        NN.silu(&h)
        return output(h, rows: rows)
    }
}

/// Multi-head attention with relative positions, gated values and a running mean.
nonisolated private struct ZapAttention {
    let norm: ZapRMSNorm
    let queryKeyPosition: Linear, valueGates: Linear, output: Linear
    let positionWeights: [Float] // (heads · positionDim) × 128
    let meanWeights: [Float]
    let heads: Int, queryDim: Int, positionDim: Int, valueDim: Int, dim: Int

    init(_ file: TZFFile, _ name: String, dim: Int, stack: Int) throws {
        self.dim = dim
        heads = try file.setting("num_heads.\(stack)", in: 1...64)
        queryDim = try file.setting("query_head_dim.\(stack)", in: 1...1024)
        positionDim = try file.setting("pos_head_dim.\(stack)", in: 1...1024)
        valueDim = try file.setting("value_head_dim.\(stack)", in: 1...1024)
        norm = try ZapRMSNorm(file, name + ".in_norm")
        queryKeyPosition = try Linear(file, name + ".qkp_in_proj", inputs: dim, outputs: heads * (2 * queryDim + positionDim))
        valueGates = try Linear(file, name + ".vg_in_proj", inputs: dim, outputs: 3 * heads * valueDim)
        output = try Linear(file, name + ".out_proj", inputs: heads * valueDim, outputs: dim)
        positionWeights = try file.values(name + ".rel_pos.weight", count: heads * positionDim * 2 * ZapPositions.freqs)
        meanWeights = try file.values(name + ".weighted_mean.weights", count: heads * valueDim)
    }

    func callAsFunction(queries: [Float], values: [Float], rows t: Int, positions: [Float]) -> [Float] {
        let width = heads * valueDim, lags = 2 * t - 1
        var normed = queries
        norm.apply(&normed, dim: dim)
        let qkp = queryKeyPosition(normed, rows: t)
        let lagScores = NN.matmul(positionWeights, positions, m: heads * positionDim, n: lags, k: 2 * ZapPositions.freqs)

        let vg = valueGates(values, rows: t)
        var v = columns(vg, rows: t, stride: 3 * width, from: 0, width: width)
        let gateIn = NN.sigmoid(columns(vg, rows: t, stride: 3 * width, from: width, width: width))
        let gateOut = NN.sigmoid(columns(vg, rows: t, stride: 3 * width, from: 2 * width, width: width))
        vDSP_vmul(v, 1, gateIn, 1, &v, 1, vDSP_Length(v.count))
        var merged = causalMean(v, rows: t, weights: meanWeights)

        let gated = v
        merged.withUnsafeMutableBufferPointer { p in
            nonisolated(unsafe) let merged = p.baseAddress!
            DispatchQueue.concurrentPerform(iterations: heads) { h in
                let out = head(h, qkp: qkp, values: gated, lagScores: lagScores, rows: t)
                // Each head adds to its own columns.
                for row in 0..<t {
                    for i in 0..<valueDim { merged[row * width + h * valueDim + i] += out[row * valueDim + i] }
                }
            }
        }
        vDSP_vmul(merged, 1, gateOut, 1, &merged, 1, vDSP_Length(merged.count))
        return output(merged, rows: t)
    }

    private func head(_ h: Int, qkp: [Float], values: [Float], lagScores: [Float], rows t: Int) -> [Float] {
        let stride = queryKeyPosition.outDim, lags = 2 * t - 1
        var q = columns(qkp, rows: t, stride: stride, from: h * queryDim, width: queryDim)
        scale(&q, by: 1 / Float(queryDim).squareRoot())
        let k = columns(qkp, rows: t, stride: stride, from: (heads + h) * queryDim, width: queryDim)
        let p = columns(qkp, rows: t, stride: stride, from: 2 * heads * queryDim + h * positionDim, width: positionDim)
        let v = columns(values, rows: t, stride: heads * valueDim, from: h * valueDim, width: valueDim)

        var scores = NN.matmul(q, NN.transpose(k, rows: t, cols: queryDim), m: t, n: t, k: queryDim)
        let byLag = lagScores.withUnsafeBufferPointer {
            NN.matmul(p, $0.baseAddress! + h * positionDim * lags, m: t, n: lags, k: positionDim)
        }
        scores.withUnsafeMutableBufferPointer { s in
            byLag.withUnsafeBufferPointer { b in
                let n = vDSP_Length(t)
                for r in 0..<t {
                    let row = s.baseAddress! + r * t
                    vDSP_vadd(row, 1, b.baseAddress! + r * lags + t - 1 - r, 1, row, 1, n)
                    var top: Float = 0
                    vDSP_maxv(row, 1, &top, n)
                    top = -top
                    vDSP_vsadd(row, 1, &top, row, 1, n)
                    var count = Int32(t)
                    vvexpf(row, row, &count)
                    var sum: Float = 0
                    vDSP_sve(row, 1, &sum, n)
                    sum = 1 / sum
                    vDSP_vsmul(row, 1, &sum, row, 1, n)
                }
            }
        }
        return NN.matmul(scores, v, m: t, n: valueDim, k: t)
    }
}

nonisolated private struct ZapLayer {
    let feedForward1: ZapFeedForward
    let attention: ZapAttention
    let convolution: (ZapConvolution, ZapFeedForward)?
    let norm: ZapSequenceNorm
    let dim: Int

    init(_ file: TZFFile, _ name: String, dim: Int, stack: Int) throws {
        self.dim = dim
        feedForward1 = try ZapFeedForward(file, name + ".feed_forward1", dim: dim)
        attention = try ZapAttention(file, name + ".self_attn", dim: dim, stack: stack)
        let kernel = try file.setting("cnn_module_kernel.\(stack)", in: 0...255)
        convolution = kernel == 0 ? nil : (try ZapConvolution(file, name + ".conv_module", dim: dim, kernel: kernel),
                                           try ZapFeedForward(file, name + ".feed_forward2", dim: dim))
        norm = try ZapSequenceNorm(file, name + ".norm")
    }

    func callAsFunction(_ input: [Float], rows: Int, positions: [Float]) -> [Float] {
        var x = input
        NN.add(&x, feedForward1(x, rows: rows))
        NN.add(&x, attention(queries: input, values: x, rows: rows, positions: positions))
        if let (conv, feedForward2) = convolution {
            NN.add(&x, conv(x, rows: rows))
            NN.add(&x, feedForward2(x, rows: rows))
        }
        // A quarter of the way from the input to the layer's result.
        scale(&x, by: 0.25)
        NN.add(&x, input, scale: 0.75)
        norm.apply(&x, dim: dim)
        var low: Float = -5, high: Float = 5
        vDSP_vclip(x, 1, &low, &high, &x, 1, vDSP_Length(x.count))
        return x
    }
}

/// Layers at one time resolution: joins `downsampling` frames into one, and adds its result back to them.
nonisolated private struct ZapStack {
    let downsampling: Int
    let project: Linear, unproject: Linear
    let inputScale: Float
    let residualScales: [Float]
    let layers: [ZapLayer]

    init(_ file: TZFFile, index: Int, baseDim: Int) throws {
        let name = "encoder.encoders.\(index)"
        let dim = try file.setting("encoder_dim.\(index)", in: 4...4096)
        let count = try file.setting("num_encoder_layers.\(index)", in: 1...64)
        downsampling = try file.setting("downsampling_factor.\(index)", in: 1...64)
        let full = baseDim * downsampling
        let weight = try file.values(name + ".proj.weight", count: dim * full)
        project = Linear(weight: weight, outputs: dim, bias: [Float](repeating: 0, count: dim))
        unproject = Linear(weight: NN.transpose(weight, rows: dim, cols: full), outputs: full, bias: [Float](repeating: 0, count: full))
        inputScale = try file.scalar(name + ".input_scale")
        residualScales = try file.values(name + ".residual_scales", count: count + 1)
        layers = try (0..<count).map { try ZapLayer(file, "\(name).layers.\($0)", dim: dim, stack: index) }
    }

    func add(to x: inout [Float], frames: Int) {
        let t = frames / downsampling
        var h = project(x, rows: t) // consecutive frames already sit side by side
        var sum = h
        scale(&sum, by: residualScales[0])
        scale(&h, by: inputScale)
        let positions = ZapPositions.basisT(t)
        for (layer, residual) in zip(layers, residualScales.dropFirst()) {
            h = layer(h, rows: t, positions: positions)
            NN.add(&sum, h, scale: residual)
        }
        NN.add(&x, unproject(sum, rows: t))
    }
}
