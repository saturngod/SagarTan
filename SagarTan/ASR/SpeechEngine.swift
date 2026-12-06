import Foundation

/// A loaded speech-to-text model. Calls may block; run them off the main thread.
nonisolated protocol SpeechEngine: AnyObject, Sendable {
    /// Transcribes 16 kHz mono samples.
    func transcribe(_ samples: [Float]) throws -> String
}
