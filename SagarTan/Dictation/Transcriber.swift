import Foundation

/// Runs the selected model in-process, off the main thread.
final class Transcriber {
    enum TranscriberError: LocalizedError {
        case notInstalled

        var errorDescription: String? { "Download a model in Settings first." }
    }

    private var engine: SpeechEngine?
    private var loadedModelID: String?

    /// Loads the model once. Safe to call repeatedly.
    func prepare(_ model: ASRModel) async throws {
        guard model.isReady else { throw TranscriberError.notInstalled }
        guard loadedModelID != model.id else { return }
        unload() // free the previous model before loading the next one
        let kind = model.kind, directory = model.localDirectory
        engine = try await Task.detached { try ASRModel.makeEngine(kind, directory: directory) }.value
        loadedModelID = model.id
    }

    /// Transcribes 16 kHz mono float samples.
    func transcribe(_ samples: [Float]) async throws -> String {
        guard let engine else { throw TranscriberError.notInstalled }
        return try await Task.detached(priority: .userInitiated) { try engine.transcribe(samples) }.value
    }

    func unload() {
        engine = nil
        loadedModelID = nil
    }
}
