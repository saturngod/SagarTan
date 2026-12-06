import Foundation

/// Runs the selected model in-process, off the main thread.
final class Transcriber {
    enum TranscriberError: LocalizedError {
        case notInstalled

        var errorDescription: String? { "Download a model in Settings first." }
    }

    private var engine: ConformerCTC?
    private var loadedModelID: String?

    /// Loads the model once. Safe to call repeatedly.
    func prepare(_ model: ASRModel) async throws {
        guard model.isReady else { throw TranscriberError.notInstalled }
        guard loadedModelID != model.id else { return }
        let dir = model.localDirectory
        engine = try await Task.detached { try ConformerCTC(directory: dir) }.value
        loadedModelID = model.id
    }

    /// Transcribes 16 kHz mono float samples.
    func transcribe(_ samples: [Float]) async throws -> String {
        guard let engine else { throw TranscriberError.notInstalled }
        return await Task.detached(priority: .userInitiated) { engine.transcribe(samples) }.value
    }

    func unload() {
        engine = nil
        loadedModelID = nil
    }
}
