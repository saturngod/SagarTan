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

    /// Antigravity correction, run only from the toolbar button.
    private(set) var isCorrecting = false
    /// Share of segments corrected so far, 0…1.
    private(set) var correctionProgress: Double = 0
    /// Segment text from before the last correction, to restore it. Cleared by a new transcript.
    private(set) var textBeforeCorrection: [Int: String]?
    @ObservationIgnored private var correctionTask: Task<Void, Never>?

    /// Segments sent to agy per run: enough context for the model, short enough to answer in time.
    private static let correctionBatch = 20

    var isBusy: Bool { phase == .loading || phase == .transcribing }

    func start(_ url: URL, model: ASRModel?, transcriber: Transcriber) {
        task?.cancel()
        cancelCorrection()
        textBeforeCorrection = nil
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
        cancelCorrection()
        textBeforeCorrection = nil
        task = nil
        phase = .idle
        fileURL = nil
        model = nil
        segments = []
        progress = 0
        duration = 0
        startedAt = nil
    }

    /// Fixes every non-empty segment with Antigravity, in batches. A segment edited while its batch is
    /// out keeps the edit. Returns the number of segments changed, or throws the first failure (segments
    /// corrected before it stay corrected).
    func correct(with agy: Antigravity) async throws -> Int {
        guard !isCorrecting, !isBusy else { return 0 }
        isCorrecting = true
        correctionProgress = 0
        defer { isCorrecting = false; correctionTask = nil }
        let pending = segments.filter { !$0.text.trimmingCharacters(in: .whitespaces).isEmpty }
        let batches = stride(from: 0, to: pending.count, by: Self.correctionBatch).map {
            Array(pending[$0..<min($0 + Self.correctionBatch, pending.count)])
        }
        var before: [Int: String] = [:]
        var changed = 0
        defer {
            // Keep the oldest text for each segment across repeated corrections.
            if !before.isEmpty { textBeforeCorrection = before.merging(textBeforeCorrection ?? [:]) { _, old in old } }
        }
        for (index, batch) in batches.enumerated() {
            try Task.checkCancellation()
            let fixed = try await agy.correctLines(batch.map(\.text))
            try Task.checkCancellation()
            for (segment, text) in zip(batch, fixed) {
                guard let i = segments.firstIndex(where: { $0.id == segment.id }),
                      segments[i].text == segment.text, !text.isEmpty, text != segment.text else { continue }
                before[segment.id] = segment.text
                segments[i].text = text
                changed += 1
            }
            correctionProgress = Double(index + 1) / Double(batches.count)
        }
        return changed
    }

    /// Runs `correct(with:)` as a cancellable task. `done` gets the result on the main actor.
    func startCorrection(with agy: Antigravity, done: @escaping (Result<Int, Error>) -> Void) {
        guard !isCorrecting else { return }
        correctionTask = Task { [weak self] in
            guard let self else { return }
            do { done(.success(try await correct(with: agy))) }
            catch is CancellationError {}
            catch { done(.failure(error)) }
        }
    }

    func cancelCorrection() {
        correctionTask?.cancel()
        correctionTask = nil
    }

    /// Puts back the text from before Antigravity changed it.
    func restoreOriginalText() {
        guard let before = textBeforeCorrection else { return }
        for i in segments.indices {
            if let text = before[segments[i].id] { segments[i].text = text }
        }
        textBeforeCorrection = nil
    }

    /// Seconds left, once there's enough progress to guess.
    var remaining: Double? {
        guard phase == .transcribing, let startedAt, progress > 0.05 else { return nil }
        let elapsed = Date.now.timeIntervalSince(startedAt)
        return elapsed / progress * (1 - progress)
    }
}
