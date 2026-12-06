import Foundation
import llama

/// Raj 0.6B or 1.7B (Qwen3-ASR fine-tunes) running on llama.cpp + libmtmd with Metal.
/// Uses the repo's GGUF files: the language model and the audio-encoder projector.
nonisolated final class RajEngine: SpeechEngine, @unchecked Sendable {
    enum Variant: Hashable, Sendable {
        case small // Raj 0.6B
        case large // Raj 1.7B

        var modelFile: String {
            switch self {
            case .small: "Raj-0.6B-Q8_0.gguf"
            case .large: "Raj-1.7B-Q8_0.gguf"
            }
        }

        var projectorFile: String {
            switch self {
            case .small: "mmproj-Raj-0.6B-Q8_0.gguf"
            case .large: "mmproj-Raj-1.7B-Q8_0.gguf"
            }
        }

        var files: [String] { [modelFile, projectorFile] }
    }

    enum EngineError: LocalizedError {
        case loadFailed(String)
        case failed(String)

        var errorDescription: String? {
            switch self {
            case let .loadFailed(what): "Couldn't load \(what). Delete the model and download it again."
            case let .failed(what): "Raj couldn't transcribe: \(what)."
            }
        }
    }

    private static let batchSize: UInt32 = 2048
    private let lock = NSLock()
    private let model: OpaquePointer
    private let context: OpaquePointer
    private let media: OpaquePointer
    private let vocab: OpaquePointer
    private let sampler: UnsafeMutablePointer<llama_sampler>
    private let batch: OpaquePointer

    init(directory: URL, variant: Variant) throws {
        Self.initializeBackend()

        var modelParams = llama_model_default_params()
        modelParams.n_gpu_layers = 999
        guard let model = llama_model_load_from_file(
            directory.appendingPathComponent(variant.modelFile).path, modelParams)
        else { throw EngineError.loadFailed(variant.modelFile) }

        var contextParams = llama_context_default_params()
        contextParams.n_ctx = 8192
        contextParams.n_batch = Self.batchSize
        contextParams.n_ubatch = Self.batchSize // audio embeddings are decoded in one non-causal ubatch
        contextParams.no_perf = true
        guard let context = llama_init_from_model(model, contextParams) else {
            llama_model_free(model)
            throw EngineError.loadFailed("the Raj context")
        }

        var mediaParams = mtmd_context_params_default()
        mediaParams.use_gpu = true
        mediaParams.print_timings = false
        guard let media = mtmd_init_from_file(
            directory.appendingPathComponent(variant.projectorFile).path, model, mediaParams)
        else {
            llama_free(context)
            llama_model_free(model)
            throw EngineError.loadFailed(variant.projectorFile)
        }

        let sampler = llama_sampler_chain_init(llama_sampler_chain_default_params())!
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy())

        self.model = model
        self.context = context
        self.media = media
        self.vocab = llama_model_get_vocab(model)
        self.sampler = sampler
        self.batch = llama_batch_ext_init(context)
    }

    deinit {
        llama_batch_ext_free(batch)
        llama_sampler_free(sampler)
        mtmd_free(media)
        llama_free(context)
        llama_model_free(model)
    }

    func transcribe(_ samples: [Float]) throws -> String {
        guard samples.count >= 8_000 else { return "" }
        lock.lock()
        defer { lock.unlock() }

        // Trailing silence so an abrupt stop doesn't cut the last word.
        let audio = samples + [Float](repeating: 0, count: 3_200)
        llama_memory_clear(llama_get_memory(context), true)
        llama_sampler_reset(sampler)

        let bitmap = audio.withUnsafeBufferPointer { mtmd_bitmap_init_from_audio($0.count, $0.baseAddress) }
        defer { mtmd_bitmap_free(bitmap) }
        let chunks = mtmd_input_chunks_init()
        defer { mtmd_input_chunks_free(chunks) }

        let marker = String(cString: mtmd_default_marker())
        let prompt = "<|im_start|>user\n\(marker)<|im_end|>\n<|im_start|>assistant\n"
        let tokenized: Int32 = prompt.withCString { cPrompt in
            var text = mtmd_input_text(text: cPrompt, text_len: strlen(cPrompt),
                                       add_special: true, parse_special: true)
            var bitmaps: [OpaquePointer?] = [bitmap]
            return mtmd_tokenize(media, chunks, &text, &bitmaps, 1)
        }
        guard tokenized == 0 else { throw EngineError.failed("audio preprocessing (\(tokenized))") }

        var position: llama_pos = 0
        guard mtmd_helper_eval_chunks(media, context, chunks, 0, 0, Int32(Self.batchSize), true, &position) == 0
        else { throw EngineError.failed("audio encoding") }

        // Greedy decoding. Roughly 15 tokens per second of speech, plus headroom.
        let maxTokens = 64 + audio.count / 16_000 * 20
        var bytes: [UInt8] = []
        var piece = [CChar](repeating: 0, count: 256)
        for _ in 0..<maxTokens {
            let token = llama_sampler_sample(sampler, context, -1)
            if llama_vocab_is_eog(vocab, token) { break }
            let n = llama_token_to_piece(vocab, token, &piece, Int32(piece.count), 0, false)
            if n > 0 { bytes += piece[0..<Int(n)].map { UInt8(bitPattern: $0) } }

            llama_batch_ext_clear(batch)
            let index = llama_batch_ext_add_token(batch, 0, token)
            var positions: [llama_pos] = [position, position, position, 0]
            llama_batch_ext_set_pos(batch, index, &positions)
            llama_batch_ext_set_output_logits(batch, index, true)
            guard llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) == 0 else {
                throw EngineError.failed("decoding")
            }
            position += 1
        }

        // Output looks like "language Burmese<asr_text>…".
        var text = String(decoding: bytes, as: UTF8.self)
        if let range = text.range(of: "<asr_text>") { text = String(text[range.upperBound...]) }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static let backend: Void = {
        llama_log_set({ _, _, _ in }, nil)
        mtmd_helper_log_set({ _, _, _ in }, nil)
        llama_backend_init()
    }()

    private static func initializeBackend() { _ = backend }
}
