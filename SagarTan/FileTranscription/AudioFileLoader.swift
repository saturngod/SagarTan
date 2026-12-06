import AVFoundation

/// Decodes an audio file (MP3, M4A, WAV, AIFF, CAF…) to 16 kHz mono Float32, which the models expect.
nonisolated enum AudioFileLoader {
    enum LoadError: LocalizedError {
        case unsupported

        var errorDescription: String? { "This file's audio format isn't supported." }
    }

    static func load(_ url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let source = file.processingFormat
        let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: AudioRecorder.sampleRate,
                                   channels: 1, interleaved: false)!
        guard let converter = AVAudioConverter(from: source, to: target) else { throw LoadError.unsupported }
        converter.downmix = true // mix stereo to mono instead of keeping only the left channel

        let inCapacity: AVAudioFrameCount = 1 << 16
        guard let input = AVAudioPCMBuffer(pcmFormat: source, frameCapacity: inCapacity) else {
            throw LoadError.unsupported
        }
        let ratio = target.sampleRate / source.sampleRate
        let outCapacity = AVAudioFrameCount(Double(inCapacity) * ratio) + 1024

        var samples: [Float] = []
        samples.reserveCapacity(Int(Double(file.length) * ratio) + 1024)
        var finished = false
        var readError: Error?

        while true {
            guard let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: outCapacity) else {
                throw LoadError.unsupported
            }
            var error: NSError?
            let status = converter.convert(to: output, error: &error) { _, status in
                if !finished && file.framePosition >= file.length { finished = true } // read() throws at EOF
                if !finished {
                    do {
                        try file.read(into: input, frameCount: inCapacity)
                    } catch {
                        readError = error
                        finished = true
                    }
                    if input.frameLength == 0 { finished = true }
                }
                if finished {
                    status.pointee = .endOfStream
                    return nil
                }
                status.pointee = .haveData
                return input
            }
            if let error { throw error }
            if let readError { throw readError }
            if let data = output.floatChannelData, output.frameLength > 0 {
                samples.append(contentsOf: UnsafeBufferPointer(start: data[0], count: Int(output.frameLength)))
            }
            if status == .endOfStream || status == .error { break }
        }
        return samples
    }
}
