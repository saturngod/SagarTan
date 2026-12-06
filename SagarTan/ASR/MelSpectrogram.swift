import Accelerate
import Foundation

/// Log-mel features matching torchaudio's MelSpectrogram(n_fft: 400, hop: 160, n_mels: 80),
/// with center/reflect padding, a periodic Hann window, power 2 and the HTK mel scale.
nonisolated struct MelSpectrogram {
    static let sampleRate = 16_000
    static let nFFT = 400
    static let hop = 160
    static let nMels = 80
    static let nFreqs = nFFT / 2 + 1

    /// DFT basis, 400 × 201, with the window folded in.
    private let cosBasis: [Float]
    private let sinBasis: [Float]
    /// Mel filterbank, 201 × 80.
    private let filterbank: [Float]

    init() {
        let n = Self.nFFT, f = Self.nFreqs
        var cosB = [Float](repeating: 0, count: n * f)
        var sinB = [Float](repeating: 0, count: n * f)
        for i in 0..<n {
            let w = 0.5 - 0.5 * cos(2 * Double.pi * Double(i) / Double(n))
            for k in 0..<f {
                let angle = 2 * Double.pi * Double(i * k % n) / Double(n)
                cosB[i * f + k] = Float(w * cos(angle))
                sinB[i * f + k] = Float(w * sin(angle))
            }
        }
        cosBasis = cosB
        sinBasis = sinB
        filterbank = Self.melFilterbank()
    }

    /// Returns (frames, features) where features is frames × 80, row-major.
    func callAsFunction(_ samples: [Float]) -> (frames: Int, features: [Float]) {
        let n = Self.nFFT, f = Self.nFreqs, pad = n / 2
        let count = samples.count
        guard count > pad + 1 else { return (0, []) }

        // Reflect padding, as torch.stft(center=True) does.
        var padded = [Float](repeating: 0, count: count + 2 * pad)
        for i in 0..<pad { padded[i] = samples[pad - i] }
        padded.replaceSubrange(pad..<pad + count, with: samples)
        for j in 0..<pad { padded[pad + count + j] = samples[count - 2 - j] }

        let frames = 1 + count / Self.hop
        var frameMatrix = [Float](repeating: 0, count: frames * n)
        padded.withUnsafeBufferPointer { src in
            frameMatrix.withUnsafeMutableBufferPointer { dst in
                for t in 0..<frames {
                    (dst.baseAddress! + t * n).update(from: src.baseAddress! + t * Self.hop, count: n)
                }
            }
        }

        var re = [Float](repeating: 0, count: frames * f)
        var im = [Float](repeating: 0, count: frames * f)
        vDSP_mmul(frameMatrix, 1, cosBasis, 1, &re, 1, vDSP_Length(frames), vDSP_Length(f), vDSP_Length(n))
        vDSP_mmul(frameMatrix, 1, sinBasis, 1, &im, 1, vDSP_Length(frames), vDSP_Length(f), vDSP_Length(n))
        var power = [Float](repeating: 0, count: frames * f)
        vDSP_vmma(re, 1, re, 1, im, 1, im, 1, &power, 1, vDSP_Length(frames * f)) // re² + im²

        var mel = [Float](repeating: 0, count: frames * Self.nMels)
        vDSP_mmul(power, 1, filterbank, 1, &mel, 1, vDSP_Length(frames), vDSP_Length(Self.nMels), vDSP_Length(f))

        var floor: Float = 1e-5
        var ceiling = Float.greatestFiniteMagnitude
        vDSP_vclip(mel, 1, &floor, &ceiling, &mel, 1, vDSP_Length(mel.count))
        var n32 = Int32(mel.count)
        vvlogf(&mel, mel, &n32)
        return (frames, mel)
    }

    private static func melFilterbank() -> [Float] {
        func hzToMel(_ f: Double) -> Double { 2595 * log10(1 + f / 700) }
        func melToHz(_ m: Double) -> Double { 700 * (pow(10, m / 2595) - 1) }

        let nyquist = Double(sampleRate / 2)
        let freqs = (0..<nFreqs).map { nyquist * Double($0) / Double(nFreqs - 1) }
        let mMax = hzToMel(nyquist)
        let points = (0..<(nMels + 2)).map { melToHz(mMax * Double($0) / Double(nMels + 1)) }

        var fb = [Float](repeating: 0, count: nFreqs * nMels)
        for m in 0..<nMels {
            let lower = points[m], center = points[m + 1], upper = points[m + 2]
            for (i, freq) in freqs.enumerated() {
                let down = (freq - lower) / (center - lower)
                let up = (upper - freq) / (upper - center)
                fb[i * nMels + m] = Float(max(0, min(down, up)))
            }
        }
        return fb
    }
}
