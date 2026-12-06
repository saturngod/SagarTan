// Derived from Nara SAR's sar_acoustic.py (Apache-2.0, Copyright 2026 Nara contributors),
// which follows fairseq2's MIT-licensed wav2vec2 (Copyright (c) Meta Platforms, Inc. and affiliates).
// Modified: ported to Swift on Accelerate. See Credits/ThirdPartyNotices.md.
import Accelerate
import Foundation

/// Native port of Nara SAR's acoustic model (fairseq2 wav2vec2 large: 7 conv feature layers,
/// a convolutional position encoder and 24 pre-norm transformer layers) on Accelerate.
/// Follows sar_acoustic.py; weights are used in place from the memory-mapped checkpoint.
nonisolated final class NaraAcoustic: @unchecked Sendable {
    static let vocabSize = 9865
    private static let model = 1024, heads = 16, headDim = 64
    private static let convSpecs: [(kernel: Int, stride: Int)] = [(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)]

    private let weights: MappedSafeTensors
    private let positionWeight: [Float] // weight-normed (1024 × 64 × 128)

    init(url: URL) throws {
        weights = try MappedSafeTensors(url: url)
        let v = try weights.tensor("encoder_frontend.pos_encoder.conv.weight_v") // 1024 × 64 × 128
        let g = try weights.tensor("encoder_frontend.pos_encoder.conv.weight_g") // 1 × 1 × 128
        let kernel = v.shape[2], rows = v.shape[0] * v.shape[1]
        var norms = [Float](repeating: 0, count: kernel)
        for r in 0..<rows {
            for k in 0..<kernel { norms[k] += v.pointer[r * kernel + k] * v.pointer[r * kernel + k] }
        }
        let scale = (0..<kernel).map { g.pointer[$0] / norms[$0].squareRoot() }
        var w = [Float](repeating: 0, count: v.count)
        for r in 0..<rows {
            for k in 0..<kernel { w[r * kernel + k] = v.pointer[r * kernel + k] * scale[k] }
        }
        positionWeight = w
        _ = try weights.tensor("final_proj.weight") // fail early on a mismatched file
    }

    /// Frame logits (frames × 9865) for normalised 16 kHz audio.
    func callAsFunction(_ audio: [Float]) throws -> (frames: Int, logits: [Float]) {
        // Feature extractor, channel-first: (channels × length).
        var x = audio, channels = 1, length = audio.count
        for (index, spec) in Self.convSpecs.enumerated() {
            let key = "encoder_frontend.feature_extractor.layers.\(index)"
            guard length >= spec.kernel else { return (0, []) }
            let out = (length - spec.kernel) / spec.stride + 1
            x = try conv1d(x, channels: channels, length: length, outLength: out,
                           kernel: spec.kernel, stride: spec.stride, key: key + ".conv")
            channels = 512
            length = out
            var t = NN.transpose(x, rows: channels, cols: length)          // time × channels
            try layerNorm(&t, rows: length, key: key + ".layer_norm")
            Self.gelu(&t)
            x = index == Self.convSpecs.count - 1 ? t : NN.transpose(t, rows: length, cols: channels)
        }
        let frames = length
        try layerNorm(&x, rows: frames, key: "encoder_frontend.post_extract_layer_norm")
        x = try linear(x, rows: frames, key: "encoder_frontend.model_dim_proj")  // frames × 1024

        NN.add(&x, try positionEncoding(x, frames: frames))

        for layer in 0..<24 {
            let key = "encoder.layers.\(layer)"
            var y = x
            try layerNorm(&y, rows: frames, key: key + ".self_attn_layer_norm")
            NN.add(&x, try attention(y, frames: frames, key: key + ".self_attn"))
            y = x
            try layerNorm(&y, rows: frames, key: key + ".ffn_layer_norm")
            var h = try linear(y, rows: frames, key: key + ".ffn.inner_proj")
            Self.gelu(&h)
            NN.add(&x, try linear(h, rows: frames, key: key + ".ffn.output_proj"))
        }
        try layerNorm(&x, rows: frames, key: "encoder.layer_norm")
        return (frames, try linear(x, rows: frames, key: "final_proj"))
    }

    // MARK: Layers

    /// y = x · Wᵀ + b, with W (out × in) used in place: computed as (W · xᵀ)ᵀ.
    private func linear(_ x: [Float], rows: Int, key: String) throws -> [Float] {
        let w = try weights.tensor(key + ".weight"), b = try weights.tensor(key + ".bias")
        let outDim = w.shape[0], inDim = w.shape[1]
        let xT = NN.transpose(x, rows: rows, cols: inDim)
        let yT = xT.withUnsafeBufferPointer { NN.matmul(w.pointer, $0.baseAddress!, m: outDim, n: rows, k: inDim) }
        var y = NN.transpose(yT, rows: outDim, cols: rows)
        y.withUnsafeMutableBufferPointer { p in
            for r in 0..<rows {
                let row = p.baseAddress! + r * outDim
                vDSP_vadd(row, 1, b.pointer, 1, row, 1, vDSP_Length(outDim))
            }
        }
        return y
    }

    private func layerNorm(_ x: inout [Float], rows: Int, key: String) throws {
        let gamma = try weights.tensor(key + ".weight").pointer, beta = try weights.tensor(key + ".bias").pointer
        let dim = x.count / rows
        x.withUnsafeMutableBufferPointer { p in
            for r in 0..<rows {
                let row = p.baseAddress! + r * dim
                var mean: Float = 0, meanSquare: Float = 0
                vDSP_meanv(row, 1, &mean, vDSP_Length(dim))
                vDSP_measqv(row, 1, &meanSquare, vDSP_Length(dim))
                var scale = 1 / (max(meanSquare - mean * mean, 0) + 1e-5).squareRoot()
                var shift = -mean * scale
                vDSP_vsmsa(row, 1, &scale, &shift, row, 1, vDSP_Length(dim))
                vDSP_vma(row, 1, gamma, 1, beta, 1, row, 1, vDSP_Length(dim))
            }
        }
    }

    /// Strided 1-D convolution without padding; input and output channel-first.
    private func conv1d(_ x: [Float], channels: Int, length: Int, outLength: Int,
                        kernel: Int, stride: Int, key: String) throws -> [Float] {
        let w = try weights.tensor(key + ".weight"), b = try weights.tensor(key + ".bias") // out × in × kernel
        let outChannels = w.shape[0], patch = channels * kernel
        // Columns: row (c·kernel + k) holds x[c][t·stride + k] for every output t.
        var columns = [Float](repeating: 0, count: patch * outLength)
        var one: Float = 1
        x.withUnsafeBufferPointer { src in
            columns.withUnsafeMutableBufferPointer { dst in
                for c in 0..<channels {
                    for k in 0..<kernel {
                        vDSP_vsmul(src.baseAddress! + c * length + k, vDSP_Stride(stride), &one,
                                   dst.baseAddress! + (c * kernel + k) * outLength, 1, vDSP_Length(outLength))
                    }
                }
            }
        }
        var y = columns.withUnsafeBufferPointer {
            NN.matmul(w.pointer, $0.baseAddress!, m: outChannels, n: outLength, k: patch)
        }
        y.withUnsafeMutableBufferPointer { p in
            for o in 0..<outChannels {
                var bias = b.pointer[o]
                let row = p.baseAddress! + o * outLength
                vDSP_vsadd(row, 1, &bias, row, 1, vDSP_Length(outLength))
            }
        }
        return y
    }

    /// Grouped conv (16 groups, kernel 128, padding 64, last frame dropped) then GELU.
    private func positionEncoding(_ x: [Float], frames: Int) throws -> [Float] {
        let bias = try weights.tensor("encoder_frontend.pos_encoder.conv.bias").pointer
        let dim = Self.model, groups = 16, perGroup = dim / groups, kernel = 128, pad = 64
        let padded = frames + 2 * pad
        let xc = NN.transpose(x, rows: frames, cols: dim) // dim × frames
        var xp = [Float](repeating: 0, count: dim * padded)
        for c in 0..<dim {
            xp.replaceSubrange(c * padded + pad ..< c * padded + pad + frames,
                               with: xc[c * frames ..< (c + 1) * frames])
        }
        var out = [Float](repeating: 0, count: dim * frames) // dim × frames
        var columns = [Float](repeating: 0, count: perGroup * kernel * frames)
        for g in 0..<groups {
            xp.withUnsafeBufferPointer { src in
                columns.withUnsafeMutableBufferPointer { dst in
                    for c in 0..<perGroup {
                        for k in 0..<kernel {
                            (dst.baseAddress! + (c * kernel + k) * frames)
                                .update(from: src.baseAddress! + (g * perGroup + c) * padded + k, count: frames)
                        }
                    }
                }
            }
            let y = positionWeight.withUnsafeBufferPointer { w in
                columns.withUnsafeBufferPointer {
                    NN.matmul(w.baseAddress! + g * perGroup * perGroup * kernel, $0.baseAddress!,
                              m: perGroup, n: frames, k: perGroup * kernel)
                }
            }
            for o in 0..<perGroup {
                let channel = g * perGroup + o
                var b = bias[channel]
                y.withUnsafeBufferPointer { src in
                    out.withUnsafeMutableBufferPointer { dst in
                        vDSP_vsadd(src.baseAddress! + o * frames, 1, &b,
                                   dst.baseAddress! + channel * frames, 1, vDSP_Length(frames))
                    }
                }
            }
        }
        Self.gelu(&out)
        return NN.transpose(out, rows: dim, cols: frames)
    }

    private func attention(_ x: [Float], frames t: Int, key: String) throws -> [Float] {
        let d = Self.model, hd = Self.headDim
        let q = try linear(x, rows: t, key: key + ".q_proj")
        let k = try linear(x, rows: t, key: key + ".k_proj")
        let v = try linear(x, rows: t, key: key + ".v_proj")
        var merged = [Float](repeating: 0, count: t * d)
        var qh = [Float](repeating: 0, count: t * hd), kh = qh, vh = qh

        for h in 0..<Self.heads {
            for row in 0..<t {
                let src = row * d + h * hd, dst = row * hd
                for i in 0..<hd {
                    qh[dst + i] = q[src + i] * 0.125
                    kh[dst + i] = k[src + i]
                    vh[dst + i] = v[src + i]
                }
            }
            let kT = NN.transpose(kh, rows: t, cols: hd)
            var scores = qh.withUnsafeBufferPointer { NN.matmul($0.baseAddress!, kT, m: t, n: t, k: hd) }
            scores.withUnsafeMutableBufferPointer { p in
                for r in 0..<t {
                    let row = p.baseAddress! + r * t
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
            let out = scores.withUnsafeBufferPointer { NN.matmul($0.baseAddress!, vh, m: t, n: hd, k: t) }
            for row in 0..<t {
                for i in 0..<hd { merged[row * d + h * hd + i] = out[row * hd + i] }
            }
        }
        return try linear(merged, rows: t, key: key + ".output_proj")
    }

    /// Exact GELU: x · Φ(x).
    private static func gelu(_ x: inout [Float]) {
        x.withUnsafeMutableBufferPointer { p in
            for i in p.indices {
                let v = p[i]
                p[i] = 0.5 * v * (1 + erff(v * 0.70710678118654752))
            }
        }
    }
}
