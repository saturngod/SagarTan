// Runs Google's Gemma 3 270M, fine-tuned for SagarTan on Burmese and English dictation cleanup
// (huggingface.co/saturngod/gemma-3-270m-burmese-fix-GGUF), on llama.cpp. Gemma is provided under and subject to the Gemma Terms
// of Use (https://ai.google.dev/gemma/terms); see Credits/ThirdPartyNotices.md.

import Foundation
import llama

/// Fixes dictated text on this Mac with a fine-tuned Gemma 3 270M, the offline alternative to agy and
/// Gemini: it applies the speaker's corrections, drops fillers, stutters and "delete that", writes
/// lists, and adds punctuation. A reply that adds anything that wasn't heard, or loses English words, is discarded.
nonisolated final class GemmaText: @unchecked Sendable {
    static let modelFile = "gemma-3-270m-burmese-fix-Q8_0.gguf"

    enum Mode: Sendable {
        /// Dictation: also apply the speaker's own corrections and drop fillers.
        case dictation
        /// Subtitle lines: keep every word, fix only punctuation and obvious slips.
        case subtitle
    }

    enum GemmaError: LocalizedError {
        case notDownloaded
        case loadFailed
        case failed(String)

        var errorDescription: String? {
            switch self {
            case .notDownloaded: "Gemma 3 270M isn't downloaded. Download it in Settings › Models."
            case .loadFailed: "Couldn't load Gemma 3 270M. Delete it in Settings › Models and download it again."
            case let .failed(what): "Gemma couldn't fix the text: \(what)."
            }
        }
    }

    private static let contextSize: UInt32 = 4096
    private static let batchSize: UInt32 = 2048
    private let lock = NSLock()
    private let model: OpaquePointer
    private let context: OpaquePointer
    private let vocab: OpaquePointer
    private let sampler: UnsafeMutablePointer<llama_sampler>
    private let batch: OpaquePointer

    init(directory: URL) throws {
        Self.initializeBackend()

        var modelParams = llama_model_default_params()
        modelParams.n_gpu_layers = 999
        guard let model = llama_model_load_from_file(directory.appendingPathComponent(Self.modelFile).path, modelParams)
        else { throw GemmaError.loadFailed }

        var contextParams = llama_context_default_params()
        contextParams.n_ctx = Self.contextSize
        contextParams.n_batch = Self.batchSize
        contextParams.no_perf = true
        guard let context = llama_init_from_model(model, contextParams) else {
            llama_model_free(model)
            throw GemmaError.loadFailed
        }

        let sampler = llama_sampler_chain_init(llama_sampler_chain_default_params())!
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy())

        self.model = model
        self.context = context
        self.vocab = llama_model_get_vocab(model)
        self.sampler = sampler
        self.batch = llama_batch_ext_init(context)
    }

    deinit {
        llama_batch_ext_free(batch)
        llama_sampler_free(sampler)
        llama_free(context)
        llama_model_free(model)
    }

    /// Returns the fixed text, or `text` itself when the reply doesn't look like a fix of it.
    /// Blocking; call it off the main thread.
    func correct(_ text: String, mode: Mode) throws -> String {
        let input = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !input.isEmpty else { return text }
        lock.lock()
        defer { lock.unlock() }

        let prompt = Self.prompt(for: input)
        let tokens = tokenize(prompt)
        let inputTokens = tokenize(input).count
        // Too long for one pass: leave it as transcribed rather than cut it.
        guard !tokens.isEmpty, tokens.count + inputTokens * 2 + 64 < Int(Self.contextSize),
              tokens.count <= Int(Self.batchSize)
        else { return text }

        llama_memory_clear(llama_get_memory(context), true)
        llama_sampler_reset(sampler)

        llama_batch_ext_clear(batch)
        for (i, token) in tokens.enumerated() {
            let index = llama_batch_ext_add_token(batch, 0, token)
            var position = llama_pos(i)
            llama_batch_ext_set_pos(batch, index, &position)
            llama_batch_ext_set_output_logits(batch, index, i == tokens.count - 1)
        }
        guard llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) == 0 else {
            throw GemmaError.failed("reading the text")
        }

        var position = llama_pos(tokens.count)
        // Lists gain a number and a line break per item.
        let maxTokens = inputTokens * 2 + 32
        var bytes: [UInt8] = []
        var piece = [CChar](repeating: 0, count: 256)
        for _ in 0..<maxTokens {
            let token = llama_sampler_sample(sampler, context, -1)
            if llama_vocab_is_eog(vocab, token) { break }
            let n = llama_token_to_piece(vocab, token, &piece, Int32(piece.count), 0, false)
            if n > 0 { bytes += piece[0..<Int(n)].map { UInt8(bitPattern: $0) } }

            llama_batch_ext_clear(batch)
            let index = llama_batch_ext_add_token(batch, 0, token)
            llama_batch_ext_set_pos(batch, index, &position)
            llama_batch_ext_set_output_logits(batch, index, true)
            guard llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) == 0 else {
                throw GemmaError.failed("writing the text")
            }
            position += 1
        }

        let reply = Self.clean(String(decoding: bytes, as: UTF8.self))
        return Self.looksLikeFix(reply, of: input, mode: mode) ? reply : text
    }

    private func tokenize(_ text: String) -> [llama_token] {
        let utf8 = Int32(text.utf8.count)
        var tokens = [llama_token](repeating: 0, count: Int(utf8) + 8)
        let count = llama_tokenize(vocab, text, utf8, &tokens, Int32(tokens.count), true, true)
        return count > 0 ? Array(tokens[0..<Int(count)]) : []
    }

    // MARK: Prompt

    /// The tuned model was trained on the transcript alone as the user turn, so no instructions or
    /// examples: they would only pull it away from what it learned.
    static func prompt(for text: String) -> String {
        "<start_of_turn>user\n\(text)<end_of_turn>\n<start_of_turn>model\n"
    }

    /// Strips what small models wrap a reply in: whitespace, quotes, a trailing turn marker.
    static func clean(_ reply: String) -> String {
        var text = reply
        if let end = text.range(of: "<end_of_turn>") { text = String(text[..<end.lowerBound]) }
        text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        for (open, close) in [("\"", "\""), ("“", "”"), ("'", "'")]
        where text.count > 1 && text.hasPrefix(open) && text.hasSuffix(close) {
            text = String(text.dropFirst().dropLast()).trimmingCharacters(in: .whitespaces)
        }
        return text
    }

    // MARK: Checking the reply

    /// A fix may delete and move what was heard and add punctuation, list numbers and line breaks,
    /// never add anything, nor drop an English word unless the speaker took something back (the model
    /// otherwise loses some: "breakfast tomorrow or maybe dinner" → "dinner tomorrow"): every Burmese syllable and other word of the reply must have been heard,
    /// no more often than heard. The one exception is an English name the training data turns a
    /// heard Burmese spelling into (ကေဘီဇက်ပေး → KBZPay). Tested on 300 unseen sentences, this
    /// rejected the two replies with an invented word and passed every other one. Subtitle lines
    /// keep every word, so there the reply must match the input apart from punctuation and spaces.
    static func looksLikeFix(_ reply: String, of input: String, mode: Mode) -> Bool {
        let heard = pieces(input), said = pieces(reply)
        guard !said.isEmpty else { return false }
        switch mode {
        case .subtitle:
            return said == heard
        case .dictation:
            var extra = said
            // Recognizers drop spaces, so a spelling counts as heard with or without them.
            let unspaced = input.filter { !$0.isWhitespace }
            for (name, part) in extra {
                let allowed = (heard[name] ?? 0) + (loanAllowance[name].map { spellings in
                    spellings.contains { unspaced.contains($0.filter { !$0.isWhitespace }) } ? part : 0 } ?? 0)
                extra[name] = part > allowed ? part - allowed : nil
            }
            return extra.isEmpty && (retracts(input, heard: heard) || droppedWords(heard: heard, said: said).isEmpty)
        }
    }

    /// English words and numbers that were heard but are missing from the reply. Fillers don't count,
    /// nor does a stutter, whose word is still there once.
    static func droppedWords(heard: [String: Int], said: [String: Int]) -> [String] {
        heard.keys.filter { word in
            said[word] == nil && !fillers.contains(word) && word.contains { $0.isASCII && ($0.isLetter || $0.isNumber) }
        }
    }

    /// Whether the speaker takes something back ("10 PM, sorry, 9 PM"), so words may go.
    static func retracts(_ input: String, heard: [String: Int]) -> Bool {
        if englishCues.contains(where: { heard[$0] != nil }) { return true }
        let unspaced = input.filter { !$0.isWhitespace }
        return burmeseCues.contains { unspaced.contains($0) }
    }

    private static let fillers: Set<String> = ["um", "uh", "er", "uhm", "hmm"]
    /// The cues in the training data (Gemma/burmese.py): INLINE_CUES, TAIL_CUES, SCRATCH_CUES and the English
    /// ones, without spaces and leaving out any that contain a shorter one. Update them after a retrain.
    private static let englishCues = ["no", "nono", "sorry", "mean", "actually", "wait", "scratch", "delete", "never", "forget"]
    private static let burmeseCues = [
        "ခဏ", "အဲလေ", "နေဦး", "ဟိုလေ", "တကယ်က", "နေပါဦး", "ဆောရီး", "အမှန်က", "မှန်တာက", "မှားပြီ", "မှားတယ်",
        "တကယ်တော့", "မှားလို့", "မဟုတ်ဘူး", "ဆိုလိုတာက", "အမှန်တော့", "ဟုတ်ပေါင်", "ပြန်ပြင်", "မဟုတ်သေးဘူး", "မှားသွား",
        "ပြန်ပြော", "ပြင်ပြော", "ပြင်မယ်", "ပြင်လိုက်မယ်", "မှားပြောမိ", "လို့ပြောမိတယ်", "မရေးနဲ့", "မရေးတော့နဲ့", "ဖျက်",
        "မထည့်နဲ့", "မယူနဲ့", "မယူတော့နဲ့",
    ]

    /// English names (lowercased, word by word) and the Burmese spellings they may stand for, from
    /// the training data's `LOANWORDS`, written by Gemma/export_loanwords.py (run it after changing them).
    private static let loanAllowance: [String: [String]] = {
        let loanwords: [String: [String]] = [
            "Acer": ["အေဆာ"],
            "Adidas": ["အာဒီဒက်စ်", "အဒီဒါစ်"],
            "AGD": ["အေဂျီဒီ"],
            "Air KBZ": ["အဲကေဘီဇက်", "အဲ ကေဘီဇက်"],
            "Alibaba": ["အလီဘာဘာ"],
            "Amazon": ["အမေဇုန်", "အမေဇုံ"],
            "Amazon ကုမ္ပဏီ": ["အမေဇုန်ကုမ္ပဏီ", "အမေဇုန် ကုမ္ပဏီ", "အမေဇုံကုမ္ပဏီ", "အမေဇုံ ကုမ္ပဏီ"],
            "Anthropic": ["အန်သရိုပစ်", "အန်သရော့ပစ်ခ်", "အန်သရော့ပစ်"],
            "Apple": ["အက်ပယ်", "အက်ပဲလ်", "အက်ပဲ"],
            "Apple ကုမ္ပဏီ": ["အက်ပယ်ကုမ္ပဏီ", "အက်ပယ် ကုမ္ပဏီ", "အက်ပဲလ်ကုမ္ပဏီ", "အက်ပဲလ် ကုမ္ပဏီ", "အက်ပဲကုမ္ပဏီ", "အက်ပဲ ကုမ္ပဏီ"],
            "Asus": ["အေဆပ်စ်"],
            "Atom": ["အက်တမ်"],
            "AYA Bank": ["ဧရာဘဏ်", "အေဝိုင်အေဘဏ်", "အေဝိုင်အေ ဘဏ်"],
            "AYA Pay": ["ဧရာပေး", "အေဝိုင်အေပေး", "အေဝိုင်အေ ပေး"],
            "birthday party": ["ဘတ်ဒေးပါတီ", "ဘတ်ဒေး ပါတီ", "ဘာ့သ်ဒေး ပါတီ"],
            "BMW": ["ဘီအမ်ဒဗလျူ"],
            "BreadTalk": ["ဘရက်ဒ်တော့"],
            "breakfast": ["ပရိတ်ဖက်", "ဘရိတ်ဖတ်", "ဘရိတ်ဖတ်စ်", "ဘရိက်ဖတ်", "ပရိတ်ဖတ်"],
            "Burger King": ["ဘာဂါကင်း", "ဘာဂါ ကင်း"],
            "Canva": ["ကန်ဗာ"],
            "CapCut": ["ကပ်ကတ်"],
            "Capital": ["ကက်ပီတယ်"],
            "CB Bank": ["စီဘီဘဏ်", "စီဘီ ဘဏ်"],
            "CB Pay": ["စီဘီပေး", "စီဘီ ပေး"],
            "Chanel": ["ရှနယ်", "ရှာနယ်လ်"],
            "ChatGPT": ["ချတ်ဂျီပီတီ", "ချက်ဂျီပီတီ", "ချတ်ဂျီပီတီး", "ချက်ဂျီပီတီး", "ချတ် ဂျီပီတီ"],
            "Chrome": ["ခရုမ်း", "ခရုံး"],
            "Citizen Pay": ["စီတီဇင်ပေး", "စီတီဇင် ပေး"],
            "City Mart": ["စီးတီးမတ်", "စီးတီး မတ်"],
            "Claude": ["ကလော့ဒ်", "ကလောက်ဒ်"],
            "Converse": ["ကွန်ဗတ်စ်"],
            "Copilot": ["ကိုပိုင်းလော့", "ကိုပိုင်းလော့တ်"],
            "Dagon Centre": ["ဒဂုံစင်တာ", "ဒဂုံ စင်တာ"],
            "deadline": ["ဒက်ဒ်လိုင်း", "ဒက်လိုင်း"],
            "DeepSeek": ["ဒီပ်ဆိခ်", "ဒိပ်ဆိ", "ဒိပ်ဆိခ်", "ဒိပ်ဆီး"],
            "Dell": ["ဒဲလ်"],
            "dinner": ["ဒင်နာ", "ဒင်နား"],
            "Dior": ["ဒီယော", "ဒီအော"],
            "Discord": ["ဒစ်စကော့"],
            "Excel": ["အက်ဆဲလ်", "အိတ်ဆဲလ်"],
            "Facebook": ["ဖေ့စ်ဘွတ်ခ်", "ဖေ့စ်ဘွတ်", "ဖေ့ဘွတ်", "ဖေ့ဘွတ်ခ်", "ဖေ့ဘုတ်", "ဖေ့စ်ဘုတ်"],
            "Figma": ["ဖစ်ဂမာ"],
            "Foodpanda": ["ဖုဒ်ပန်ဒါ", "ဖွတ်ပန်ဒါ"],
            "Gemini": ["ဂျင်မီနိုင်း", "ဂျေမီနိုင်း", "ဂျက်မနိုင်း", "ဂျမ်မနိုင်း", "ဂျမ်မီနိုင်း", "ဂျက်မီနိုင်း", "ဂျီမီနိုင်း"],
            "GitHub": ["ဂစ်ဟပ်", "ဂစ်ဟပ်ဘ်"],
            "Gmail": ["ဂျီမေးလ်", "ဂျီမေး"],
            "Gong Cha": ["ဂေါင်ချာ", "ဂေါင်းချာ"],
            "Google": ["ဂူဂဲလ်", "ဂူဂယ်", "ဂူဂဲ", "ဂူဂေါ", "ဂူကယ်", "ကူဂယ်", "ဂူးဂဲလ်", "ဂူးဂဲ", "ဂူဂဲ့"],
            "Google Docs": ["ဂူဂယ် ဒေါ့ခ်", "ဂူဂယ်ဒေါ့ခ်", "ဂူဂဲလ် ဒေါ့ခ်", "ဂူဂဲလ်ဒေါ့ခ်"],
            "Google Drive": ["ဂူဂယ် ဒရိုက်ဗ်", "ဂူဂယ်ဒရိုက်ဗ်", "ဂူဂဲလ် ဒရိုက်ဗ်", "ဂူဂဲလ်ဒရိုက်ဗ်"],
            "Google Maps": ["ဂူဂဲလ် မက်ပ်", "ဂူဂဲလ်မက်ပ်", "ဂူဂယ် မက်ပ်", "ဂူဂယ်မက်ပ်", "ဂူဂယ်မက်"],
            "Google Meet": ["ဂူဂဲလ် မိ", "ဂူဂယ်မိ", "ဂူဂဲလ်မိ", "ဂူဂယ် မိ"],
            "Google Sheets": ["ဂူဂယ် ရှီး", "ဂူဂယ်ရှီး", "ဂူဂဲလ် ရှီး", "ဂူဂဲလ်ရှီး"],
            "Google ကုမ္ပဏီ": ["ဂူဂဲလ်ကုမ္ပဏီ", "ဂူဂဲလ် ကုမ္ပဏီ", "ဂူဂယ်ကုမ္ပဏီ", "ဂူဂယ် ကုမ္ပဏီ", "ဂူဂဲကုမ္ပဏီ", "ဂူဂဲ ကုမ္ပဏီ", "ဂူဂေါကုမ္ပဏီ", "ဂူဂေါ ကုမ္ပဏီ", "ဂူကယ်ကုမ္ပဏီ", "ဂူကယ် ကုမ္ပဏီ", "ကူဂယ်ကုမ္ပဏီ", "ကူဂယ် ကုမ္ပဏီ", "ဂူးဂဲလ်ကုမ္ပဏီ", "ဂူးဂဲလ် ကုမ္ပဏီ", "ကူကယ်ကုမ္ပဏီ", "ကူကယ် ကုမ္ပဏီ"],
            "Grab": ["ဂရက်ဘ်", "ဂရပ်"],
            "GrabFood": ["ဂရက်ဘ်ဖုဒ်", "ဂရပ်ဖုဒ်"],
            "Grok": ["ဂရော့ခ်", "ဂရော့"],
            "Gucci": ["ဂူဂျီ", "ဂူချီ", "ဂွချီ"],
            "Honda": ["ဟွန်ဒါ"],
            "Honor": ["ဟွန်နာ", "အော်နာ"],
            "HP": ["အိတ်ချ်ပီ"],
            "Huawei": ["ဟွာဝေး"],
            "Huawei ကုမ္ပဏီ": ["ဟွာဝေးကုမ္ပဏီ", "ဟွာဝေး ကုမ္ပဏီ"],
            "Hyundai": ["ဟွန်ဒိုင်း"],
            "Instagram": ["အင်စတာဂရမ်"],
            "Intel": ["အင်တဲလ်", "အင်တယ်လ်"],
            "iPad": ["အိုင်ပက်", "အိုင်ပက်ဒ်"],
            "iPhone": ["အိုင်ဖုန်း"],
            "JJ Express": ["ဂျေဂျေ", "ဂျေဂျေအိတ်စ်ပရက်စ်", "ဂျေဂျေ အိတ်စ်ပရက်စ်"],
            "Junction City": ["ဂျန်းရှင်းစီးတီး", "ဂျန်းရှင်း စီးတီး"],
            "Junction Square": ["ဂျန်းရှင်းစကွဲ", "ဂျန်းရှင်း စကွဲ"],
            "KBZ Bank": ["ကေဘီဇက်ဘဏ်", "ကေဘီဇက် ဘဏ်"],
            "KBZPay": ["ကေဘီဇက်ပေး", "ကေဘီဇက် ပေး"],
            "KFC": ["ကေအက်ဖ်စီ"],
            "Kia": ["ကီယာ"],
            "KPay": ["ကေပေး", "ကေ ပေး"],
            "Lazada": ["လာဇာဒါ"],
            "Lenovo": ["လီနိုဗို"],
            "LinkedIn": ["လင့်ခ်အင်", "လင့်အင်"],
            "Lotteria": ["လော်တေးရီးယား", "လော့တေးရီးယား"],
            "Louis Vuitton": ["လူဝီဗီတွန်", "လူးဝီး ဗီတွန်", "လူဝီ ဗီတွန်"],
            "lunch": ["လန့်ချ်", "လန်ချ်", "လန့်ချ"],
            "MAB": ["အမ်အေဘီ"],
            "MacBook": ["မက်ဘွတ်", "မက်ဘွတ်ခ်"],
            "MAI": ["အမ်အေအိုင်"],
            "Mandalar Minn": ["မန္တလာမင်း"],
            "Marketplace": ["မားကတ်ပလေ့စ်"],
            "Mazda": ["မက်ဇ်ဒါ"],
            "McDonald's": ["မက်ဒေါ်နယ်", "မက်ဒေါ်နယ်လ်"],
            "meeting": ["မီတင်", "မီတင်း"],
            "Mercedes": ["မာစီဒီး", "မာစီးဒီး"],
            "Messenger": ["မက်ဆင်ဂျာ"],
            "Meta": ["မက်တာ"],
            "Meta ကုမ္ပဏီ": ["မက်တာကုမ္ပဏီ", "မက်တာ ကုမ္ပဏီ"],
            "Microsoft": ["မိုက်ခရိုဆော့ဖ်", "မိုက်ခရိုဆော့", "မိုက်ကရိုဆော့ဖ်", "မိုက်ကရိုဆော့", "မိုက်ခရိုဆော့ဖ့်", "မိုက်ကရိုဆော့ဖ့်", "မိုက်ခရို ဆော့", "မိုက်ခရိုဆော့စ်", "မိုက်ခရိုဆောင့်", "မိုက်ကရိုဆောင့်", "မိုက်ခရိုဆော့ခ်"],
            "Microsoft Excel": ["မိုက်ခရိုဆော့ဖ် အက်ဆဲလ်", "မိုက်ခရိုဆော့ဖ်အက်ဆဲလ်", "မိုက်ခရိုဆော့ အက်ဆဲလ်", "မိုက်ခရိုဆော့အက်ဆဲလ်"],
            "Microsoft Office": ["မိုက်ခရိုဆော့ဖ် အော့ဖစ်", "မိုက်ခရိုဆော့ဖ်အော့ဖစ်", "မိုက်ခရိုဆော့ အော့ဖစ်", "မိုက်ခရိုဆော့အော့ဖစ်"],
            "Microsoft Teams": ["မိုက်ခရိုဆော့ဖ် တီးမ်", "မိုက်ခရိုဆော့ဖ်တီးမ်", "မိုက်ခရိုဆော့ တီးမ်", "မိုက်ခရိုဆော့တီးမ်"],
            "Microsoft Word": ["မိုက်ခရိုဆော့ဖ် ဝေါ့ဒ်", "မိုက်ခရိုဆော့ဖ်ဝေါ့ဒ်", "မိုက်ခရိုဆော့ ဝေါ့ဒ်", "မိုက်ခရိုဆော့ဝေါ့ဒ်"],
            "Microsoft ကုမ္ပဏီ": ["မိုက်ခရိုဆော့ဖ်ကုမ္ပဏီ", "မိုက်ခရိုဆော့ဖ် ကုမ္ပဏီ", "မိုက်ခရိုဆော့ကုမ္ပဏီ", "မိုက်ခရိုဆော့ ကုမ္ပဏီ", "မိုက်ကရိုဆော့ဖ်ကုမ္ပဏီ", "မိုက်ကရိုဆော့ဖ် ကုမ္ပဏီ", "မိုက်ကရိုဆော့ကုမ္ပဏီ", "မိုက်ကရိုဆော့ ကုမ္ပဏီ", "မိုက်ခရိုဆော့ဖ့်ကုမ္ပဏီ", "မိုက်ခရိုဆော့ဖ့် ကုမ္ပဏီ", "မိုက်ကရိုဆော့ဖ့်ကုမ္ပဏီ", "မိုက်ကရိုဆော့ဖ့် ကုမ္ပဏီ", "မိုက်ခရိုဆော့စ်ကုမ္ပဏီ", "မိုက်ခရိုဆော့စ် ကုမ္ပဏီ"],
            "Midjourney": ["မစ်ဂျာနီ", "မစ်ဒ်ဂျာနီ"],
            "Mitsubishi": ["မစ်ဆူဘီရှီ"],
            "MNA": ["အမ်အန်အေ"],
            "MPT": ["အမ်ပီတီ"],
            "Myanmar Plaza": ["မြန်မာပလာဇာ", "မြန်မာ ပလာဇာ"],
            "Mytel": ["မိုင်တယ်", "မိုင်တဲလ်"],
            "Netflix": ["နက်ဖလစ်", "နက်ဖလစ်ခ်"],
            "Nike": ["နိုက်ကီ", "နိုင်ကီ"],
            "Ninja Van": ["နင်ဂျာဗန်", "နင်ဂျာ ဗန်"],
            "Nissan": ["နစ်ဆန်း"],
            "Notion": ["နိုရှင်း"],
            "Nvidia": ["အန်ဗီဒီယာ", "အင်ဗီဒီယာ"],
            "Nvidia ကုမ္ပဏီ": ["အန်ဗီဒီယာကုမ္ပဏီ", "အန်ဗီဒီယာ ကုမ္ပဏီ", "အင်ဗီဒီယာကုမ္ပဏီ", "အင်ဗီဒီယာ ကုမ္ပဏီ"],
            "Ocean": ["အိုးရှင်း"],
            "OneDrive": ["ဝမ်းဒရိုက်ဗ်", "ဝမ်းဒရိုက်"],
            "OnePay": ["ဝမ်းပေး", "ဝမ်း ပေး"],
            "OnePlus": ["ဝမ်းပလပ်စ်", "ဝမ်းပလပ်"],
            "Ooredoo": ["အူရီဒူး"],
            "OpenAI": ["အိုးပင်းအေအိုင်", "အိုပင်အေအိုင်", "အိုးပန်းအေအိုင်", "အိုပန်းအေအိုင်", "အိုးပင် အေအိုင်", "အိုပင်းအေအိုင်", "အိုးပန်း အေအိုင်", "အိုပန်အေအိုင်", "အိုးပန်အေအိုင်"],
            "OpenAI ကုမ္ပဏီ": ["အိုးပင်းအေအိုင်ကုမ္ပဏီ", "အိုးပင်းအေအိုင် ကုမ္ပဏီ", "အိုပင်အေအိုင်ကုမ္ပဏီ", "အိုပင်အေအိုင် ကုမ္ပဏီ", "အိုးပန်းအေအိုင်ကုမ္ပဏီ", "အိုးပန်းအေအိုင် ကုမ္ပဏီ", "အိုပန်းအေအိုင်ကုမ္ပဏီ", "အိုပန်းအေအိုင် ကုမ္ပဏီ", "အိုပင်းအေအိုင်ကုမ္ပဏီ", "အိုပင်းအေအိုင် ကုမ္ပဏီ"],
            "Oppo": ["အော်ပို", "အိုပို"],
            "Outlook": ["အောက်လုတ်", "အောက်လွတ်"],
            "PDF": ["ပီဒီအက်ဖ်"],
            "Perplexity": ["ပါပလက်စီတီ", "ပါပလက်ဆီတီ"],
            "Photoshop": ["ဖိုတိုရှော့", "ဖိုတိုရှော့ပ်"],
            "Pizza Hut": ["ပီဇာဟတ်", "ပီဇာ ဟတ်"],
            "PowerPoint": ["ပါဝါပွိုင့်"],
            "Prada": ["ပရာဒါ"],
            "presentation": ["ပရီဇင်တေးရှင်း", "ပရက်ဇင်တေးရှင်း"],
            "Puma": ["ပျူးမား", "ပူမာ"],
            "Realme": ["ရီးလ်မီ"],
            "Redmi": ["ရက်ဒ်မီ"],
            "Rolex": ["ရိုလက်စ်", "ရိုလက်ခ်စ်"],
            "Royal Express": ["ရွိုင်ရယ်အိတ်စ်ပရက်စ်", "ရွိုင်ရယ် အိတ်စ်ပရက်စ်"],
            "Safari": ["ဆာဖာရီ"],
            "Samsung": ["ဆမ်ဆောင်း"],
            "Samsung ကုမ္ပဏီ": ["ဆမ်ဆောင်းကုမ္ပဏီ", "ဆမ်ဆောင်း ကုမ္ပဏီ"],
            "Sein Gay Har": ["စိန်ဂေဟာ", "စိန် ဂေဟာ"],
            "Shein": ["ရှီးအင်း"],
            "Shopee": ["ရှော့ပီး", "ရှော့ပီ"],
            "Shwe Mandalar": ["ရွှေမန္တလာ"],
            "Slack": ["စလက်ခ်"],
            "Sony": ["ဆိုနီ"],
            "Sony ကုမ္ပဏီ": ["ဆိုနီကုမ္ပဏီ", "ဆိုနီ ကုမ္ပဏီ"],
            "Spotify": ["စပေါ်တီဖိုင်"],
            "Starbucks": ["စတားဘတ်", "စတားဘတ်ခ်"],
            "Suzuki": ["ဆူဇူကီး"],
            "Taobao": ["တောင်ဘောင်", "ထောင်ဘောင်"],
            "Teams": ["တီးမ်", "တီးမ်း"],
            "Telegram": ["တယ်လီဂရမ်"],
            "Temu": ["တီမူး"],
            "Tesla": ["တက်စလာ", "တက်စ်လာ"],
            "Tesla ကုမ္ပဏီ": ["တက်စလာကုမ္ပဏီ", "တက်စလာ ကုမ္ပဏီ", "တက်စ်လာကုမ္ပဏီ", "တက်စ်လာ ကုမ္ပဏီ"],
            "Threads": ["သရက်စ်", "သရက်ဒ်"],
            "TikTok": ["တစ်တော့", "တိတ်တော့ခ်", "တစ်တော့ခ်"],
            "Times City": ["တိုင်းမ်စီးတီး", "တိုင်းမ် စီးတီး"],
            "Toyota": ["တိုယိုတာ"],
            "Toyota ကုမ္ပဏီ": ["တိုယိုတာကုမ္ပဏီ", "တိုယိုတာ ကုမ္ပဏီ"],
            "TrueMoney": ["ထရူးမန်းနီး", "ထရူး မန်းနီး"],
            "Twitter": ["တွစ်တာ"],
            "UAB": ["ယူအေဘီ"],
            "Uniqlo": ["ယူနီကလို"],
            "Viber": ["ဗိုက်ဘာ"],
            "Vivo": ["ဗီဗို"],
            "Wave Money": ["ဝေ့ဗ်မန်းနီး", "ဝေ့မန်းနီး", "ဝေ့ဗ် မန်းနီး", "ဝေ့ မန်းနီး"],
            "WavePay": ["ဝေ့ဗ်ပေး", "ဝေ့ပေး", "ဝေ့ဖ်ပေး"],
            "WeChat": ["ဝီချက်"],
            "weekend trip": ["ဝီကန်းထရစ်", "ဝီကန်း ထရစ်", "ဝီကင် ထရစ်"],
            "WhatsApp": ["ဝှတ်စ်အက်ပ်", "ဝပ်ဆက်"],
            "Windows": ["ဝင်းဒိုး", "ဝင်းဒိုးစ်"],
            "Word": ["ဝေါ့ဒ်"],
            "Xiaomi": ["ရှောင်မီ"],
            "Yamaha": ["ယာမာဟာ"],
            "YKKO": ["ဝိုင်ကေကေအို"],
            "Yoma Bank": ["ရိုးမဘဏ်", "ရိုးမ ဘဏ်"],
            "YouTube": ["ယူကျု", "ယူကျုပ်", "ယူကျူ့", "ယူကျုတ်", "ယူတျု"],
            "Zara": ["ဇာရာ"],
            "Zoom": ["ဇွမ်း", "ဇုမ်း"],
        ]
        var allowance: [String: [String]] = [:]
        for (english, spellings) in loanwords {
            // English words only: the Burmese in "Google ကုမ္ပဏီ" must still have been heard.
            for word in english.lowercased().split(separator: " ") where word.allSatisfy(\.isASCII) {
                allowance[String(word), default: []] += spellings
            }
        }
        return allowance
    }()

    /// Counts of Burmese syllables and other words (lowercased), leaving out punctuation and the
    /// numbers that start list lines (၁။). Same split as the training data's `syllables`.
    static func pieces(_ text: String) -> [String: Int] {
        var text = listNumber.stringByReplacingMatches(
            in: text, range: NSRange(text.startIndex..., in: text), withTemplate: "$1")
        text = String(text.lowercased().unicodeScalars.map { scalar -> Character in
            punctuation.contains(scalar) ? " " : Character(scalar)
        })
        var counts: [String: Int] = [:]
        for chunk in text.split(whereSeparator: \.isWhitespace) {
            var word = ""
            var burmese: Bool?
            func flush() {
                guard !word.isEmpty else { return }
                if burmese == true {
                    let range = NSRange(word.startIndex..., in: word)
                    let split = syllableStart.stringByReplacingMatches(in: word, range: range, withTemplate: " $1")
                    for syllable in split.split(separator: " ") { counts[String(syllable), default: 0] += 1 }
                } else {
                    counts[word, default: 0] += 1
                }
                word = ""
            }
            for scalar in chunk.unicodeScalars {
                let isBurmese = (0x1000...0x109F).contains(scalar.value)
                if burmese != nil, burmese != isBurmese { flush() }
                burmese = isBurmese
                word.unicodeScalars.append(scalar)
            }
            flush()
        }
        return counts
    }

    private static let punctuation = CharacterSet(charactersIn: ".,?!'\"။၊")
    private static let listNumber = try! NSRegularExpression(pattern: "(^|\n)[၀-၉]+။ ")
    private static let syllableStart = try! NSRegularExpression(
        pattern: #"((?<!\u1039)[\u1000-\u1021](?![\u103A\u1039])|[a-zA-Z0-9\u1023-\u102A\u103F\u104C-\u104F\u1040-\u1049\u104A\u104B])"#)

    private static let backend: Void = {
        llama_log_set({ _, _, _ in }, nil)
        llama_backend_init()
    }()

    private static func initializeBackend() { _ = backend }
}
