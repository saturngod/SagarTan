import AudioToolbox
import Foundation

/// Records the microphone as 16 kHz mono Float32, which the model expects.
///
/// Uses an AudioQueue rather than AVAudioEngine: the engine's input node stays locked to the
/// system default (aggregate) device's format, so picking a specific microphone whose sample rate
/// differs leaves it running with no audio. An AudioQueue takes a device UID and converts to our
/// format itself.
nonisolated final class AudioRecorder: @unchecked Sendable {
    static let sampleRate: Double = 16_000

    private let lock = NSLock()
    private var samples: [Float] = []
    private var level: Float = 0
    private var queue: AudioQueueRef?
    private let callbackQueue = DispatchQueue(label: "SagarTan.AudioRecorder")

    /// Starts recording from the device with `deviceUID`, or from the system default input when nil.
    func start(deviceUID: String?) throws {
        stop()
        lock.withLock {
            samples.removeAll(keepingCapacity: true)
            level = 0
        }
        var format = AudioStreamBasicDescription(
            mSampleRate: Self.sampleRate, mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
            mBytesPerPacket: 4, mFramesPerPacket: 1, mBytesPerFrame: 4,
            mChannelsPerFrame: 1, mBitsPerChannel: 32, mReserved: 0)

        var newQueue: AudioQueueRef?
        try check(AudioQueueNewInputWithDispatchQueue(&newQueue, &format, 0, callbackQueue) {
            [weak self] queue, buffer, _, _, _ in
            let count = Int(buffer.pointee.mAudioDataByteSize) / MemoryLayout<Float>.size
            if count > 0 {
                let data = buffer.pointee.mAudioData.assumingMemoryBound(to: Float.self)
                self?.process(Array(UnsafeBufferPointer(start: data, count: count)))
            }
            AudioQueueEnqueueBuffer(queue, buffer, 0, nil)
        })
        guard let newQueue else { throw NSError(domain: NSOSStatusErrorDomain, code: Int(kAudio_ParamError)) }
        do {
            if let deviceUID {
                // The property's value is the CFString reference itself.
                try check(withUnsafePointer(to: deviceUID as CFString) { uid in
                    AudioQueueSetProperty(newQueue, kAudioQueueProperty_CurrentDevice,
                                          uid, UInt32(MemoryLayout<CFString>.size))
                })
            }
            // Three 100 ms buffers.
            let bytes = UInt32(Self.sampleRate / 10) * 4
            for _ in 0..<3 {
                var buffer: AudioQueueBufferRef?
                try check(AudioQueueAllocateBuffer(newQueue, bytes, &buffer))
                if let buffer { AudioQueueEnqueueBuffer(newQueue, buffer, 0, nil) }
            }
            try check(AudioQueueStart(newQueue, nil))
        } catch {
            AudioQueueDispose(newQueue, true)
            throw error
        }
        lock.withLock { queue = newQueue }
    }

    func stop() {
        guard let queue = lock.withLock({ () -> AudioQueueRef? in
            defer { self.queue = nil }
            return self.queue
        }) else { return }
        AudioQueueStop(queue, true)
        AudioQueueDispose(queue, true)
    }

    /// Copy of everything recorded so far.
    var snapshot: [Float] { lock.withLock { samples } }

    /// Recent loudness, 0…1, for the waveform.
    var currentLevel: Float { lock.withLock { level } }

    private func process(_ chunk: [Float]) {
        let rms = sqrt(chunk.reduce(0) { $0 + $1 * $1 } / Float(chunk.count))
        let normalized = min(1, max(0, (20 * log10(max(rms, 1e-6)) + 55) / 45))
        lock.withLock {
            samples.append(contentsOf: chunk)
            level = level * 0.5 + normalized * 0.5
        }
    }

    private func check(_ status: OSStatus) throws {
        if status != noErr { throw NSError(domain: NSOSStatusErrorDomain, code: Int(status)) }
    }
}
