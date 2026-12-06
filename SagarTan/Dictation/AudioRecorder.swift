import AudioToolbox
import AVFoundation
import CoreAudio

/// Records the microphone as 16 kHz mono Float32, which the model expects.
nonisolated final class AudioRecorder: @unchecked Sendable {
    static let sampleRate: Double = 16_000

    private var engine = AVAudioEngine()
    private let lock = NSLock()
    private var samples: [Float] = []
    private var level: Float = 0
    private var converter: AVAudioConverter?
    private let target = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                       sampleRate: AudioRecorder.sampleRate,
                                       channels: 1, interleaved: false)!

    /// Starts recording from `deviceID`, or from the system default input when nil.
    func start(deviceID: AudioDeviceID?) throws {
        lock.withLock {
            samples.removeAll(keepingCapacity: true)
            level = 0
        }
        // A fresh engine each time, so switching back to the default device takes effect.
        engine = AVAudioEngine()
        let input = engine.inputNode
        if var id = deviceID {
            func setDevice(_ unit: AudioUnit?) -> OSStatus {
                guard let unit else { return noErr }
                return AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice,
                                            kAudioUnitScope_Global, 0, &id,
                                            UInt32(MemoryLayout<AudioDeviceID>.size))
            }
            let status: OSStatus
            if #available(macOS 27.0, *) {
                status = input.withAudioUnit { (unit: borrowing AudioUnit?) in setDevice(copy unit) }
            } else {
                status = setDevice(input.audioUnit)
            }
            if status != noErr { throw NSError(domain: NSOSStatusErrorDomain, code: Int(status)) }
        }
        let format = input.outputFormat(forBus: 0)
        converter = AVAudioConverter(from: format, to: target)
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 2048, format: format) { [weak self] buffer, _ in
            self?.process(buffer)
        }
        engine.prepare()
        try engine.start()
    }

    func stop() {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
    }

    /// Copy of everything recorded so far.
    var snapshot: [Float] { lock.withLock { samples } }

    /// Recent loudness, 0…1, for the waveform.
    var currentLevel: Float { lock.withLock { level } }

    private func process(_ buffer: AVAudioPCMBuffer) {
        guard let converter else { return }
        let ratio = target.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else { return }

        var consumed = false
        var error: NSError?
        converter.convert(to: out, error: &error) { _, status in
            if consumed {
                status.pointee = .noDataNow
                return nil
            }
            consumed = true
            status.pointee = .haveData
            return buffer
        }
        guard error == nil, let data = out.floatChannelData else { return }
        let chunk = Array(UnsafeBufferPointer(start: data[0], count: Int(out.frameLength)))
        guard !chunk.isEmpty else { return }

        let rms = sqrt(chunk.reduce(0) { $0 + $1 * $1 } / Float(chunk.count))
        let normalized = min(1, max(0, (20 * log10(max(rms, 1e-6)) + 55) / 45))
        lock.withLock {
            samples.append(contentsOf: chunk)
            level = level * 0.5 + normalized * 0.5
        }
    }
}
