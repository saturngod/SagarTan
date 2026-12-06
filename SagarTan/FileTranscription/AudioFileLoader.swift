import Accelerate
import AVFoundation

/// Decodes the sound of an audio or video file (MP3, M4A, WAV, AIFF, CAF, MP4, MOV, M4V…) to 16 kHz mono
/// Float32, which the models expect. Video frames are never decoded: only the audio track is read.
nonisolated enum AudioFileLoader {
    enum LoadError: LocalizedError {
        case unsupported
        case noAudio

        var errorDescription: String? {
            switch self {
            case .unsupported: "This file's format isn't supported."
            case .noAudio: "This file has no sound to transcribe."
            }
        }
    }

    static func load(_ url: URL) async throws -> [Float] {
        let asset = AVURLAsset(url: url)
        guard try await asset.load(.isReadable) else { throw LoadError.unsupported }
        let tracks = try await asset.loadTracks(withMediaType: .audio)
        guard !tracks.isEmpty else { throw LoadError.noAudio }

        let reader = try AVAssetReader(asset: asset)
        // The mix output resamples, converts and downmixes (all audio tracks, all channels) to one mono stream.
        let output = AVAssetReaderAudioMixOutput(audioTracks: tracks, audioSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: AudioRecorder.sampleRate,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false,
        ])
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw LoadError.unsupported }
        reader.add(output)
        try reader.start()

        var samples: [Float] = []
        if let duration = try? await asset.load(.duration), duration.isNumeric {
            samples.reserveCapacity(Int(duration.seconds * AudioRecorder.sampleRate) + 1024)
        }
        while let buffer = output.copyNextSampleBuffer() {
            try Task.checkCancellation()
            guard let block = CMSampleBufferGetDataBuffer(buffer) else { continue }
            var length = 0
            var pointer: UnsafeMutablePointer<CChar>?
            guard CMBlockBufferGetDataPointer(block, atOffset: 0, lengthAtOffsetOut: nil,
                                              totalLengthOut: &length, dataPointerOut: &pointer) == noErr,
                  let pointer else { continue }
            if CMBlockBufferIsRangeContiguous(block, atOffset: 0, length: length) {
                pointer.withMemoryRebound(to: Float.self, capacity: length / 4) {
                    samples.append(contentsOf: UnsafeBufferPointer(start: $0, count: length / 4))
                }
            } else {
                var chunk = [Float](repeating: 0, count: length / 4)
                chunk.withUnsafeMutableBytes {
                    _ = CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: length, destination: $0.baseAddress!)
                }
                samples.append(contentsOf: chunk)
            }
        }
        if reader.status == .failed { throw reader.error ?? LoadError.unsupported }
        // The downmix adds channels at -3 dB, so loud stereo can pass full scale: bring it back to ±1.
        var peak: Float = 0
        vDSP_maxmgv(samples, 1, &peak, vDSP_Length(samples.count))
        if peak > 1 { vDSP.multiply(1 / peak, samples, result: &samples) }
        return samples
    }
}
