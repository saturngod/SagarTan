import Foundation
import Observation

/// Transcribes a dropped audio file segment by segment, keeping timestamps for SRT.
@Observable
final class FileTranscription {
    enum Phase: Equatable {
        case idle
        case loading
        case transcribing
        case done
        case failed(String)
    }

    private(set) var phase: Phase = .idle
    private(set) var fileURL: URL?
    /// The model that produced `segments`, which can differ from the picker after a change.
    private(set) var model: ASRModel?
    /// Editable, so mistakes can be fixed before export.
    var segments: [TranscriptSegment] = []
    private(set) var progress: Double = 0
    private(set) var duration: Double = 0
    /// When transcription (not loading) began, for the time-remaining estimate.
    private(set) var startedAt: Date?
    @ObservationIgnored private var task: Task<Void, Never>?

    var isBusy: Bool { phase == .loading || phase == .transcribing }

    func start(_ url: URL, model: ASRModel?, transcriber: Transcriber) {
        task?.cancel()
        fileURL = url
        self.model = model
        segments = []
        progress = 0
        duration = 0
        startedAt = nil
        guard let model, model.isReady else {
            phase = .failed("Download a model in SagarTan Settings first.")
            return
        }
        phase = .loading
        task = Task { [weak self] in
            guard let self else { return }
            do {
                async let loading = Task.detached(priority: .userInitiated) {
                    let samples = try await AudioFileLoader.load(url)
                    return (samples, SpeechSegmenter.segments(samples))
                }.value
                try await transcriber.prepare(model)
                let (samples, ranges) = try await loading
                try Task.checkCancellation()

                let rate = AudioRecorder.sampleRate
                duration = Double(samples.count) / rate
                phase = .transcribing
                startedAt = .now
                for (index, range) in ranges.enumerated() {
                    try Task.checkCancellation()
                    let text = try await transcriber.transcribe(Array(samples[range]))
                    try Task.checkCancellation()
                    segments.append(TranscriptSegment(
                        id: index,
                        start: Double(range.lowerBound) / rate,
                        end: Double(range.upperBound) / rate,
                        text: text.trimmingCharacters(in: .whitespacesAndNewlines)))
                    progress = Double(index + 1) / Double(ranges.count)
                }
                progress = 1
                phase = .done
            } catch is CancellationError {
                // reset() or a new file took over.
            } catch {
                phase = .failed(error.localizedDescription)
            }
        }
    }

    func cancel() {
        task?.cancel()
        task = nil
        phase = segments.isEmpty ? .idle : .done
    }

    func reset() {
        task?.cancel()
        task = nil
        phase = .idle
        fileURL = nil
        model = nil
        segments = []
        progress = 0
        duration = 0
        startedAt = nil
    }

    /// Seconds left, once there's enough progress to guess.
    var remaining: Double? {
        guard phase == .transcribing, let startedAt, progress > 0.05 else { return nil }
        let elapsed = Date.now.timeIntervalSince(startedAt)
        return elapsed / progress * (1 - progress)
    }
}
