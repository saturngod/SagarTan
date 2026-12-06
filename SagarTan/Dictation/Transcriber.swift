import Foundation

/// Talks to sagartan_helper.py over JSON lines on stdin/stdout.
final class Transcriber {
    enum TranscriberError: LocalizedError {
        case notInstalled
        case helperMissing
        case helperExited
        case failed(String)

        var errorDescription: String? {
            switch self {
            case .notInstalled: "Download a model in Settings first."
            case .helperMissing: "sagartan_helper.py is missing from the app bundle."
            case .helperExited: "The transcription helper stopped. See Console for details."
            case let .failed(msg): msg
            }
        }
    }

    private var process: Process?
    private var stdin: FileHandle?
    private var buffer = Data()
    private var nextID = 0
    private var pending: [Int: CheckedContinuation<[String: Any], Error>] = [:]
    private var loadedModelID: String?
    /// The in-process engine, when the current model runs natively.
    private var native: ConformerCTC?
    private var nativeModelID: String?

    /// Loads the model (and starts the Python helper if the model needs it). Safe to call repeatedly.
    func prepare(_ model: ASRModel) async throws {
        guard model.isReady else { throw TranscriberError.notInstalled }
        if model.isNative {
            if nativeModelID != model.id {
                let dir = model.localDirectory
                native = try await Task.detached { try ConformerCTC(directory: dir) }.value
                nativeModelID = model.id
            }
            return
        }
        native = nil
        nativeModelID = nil
        guard FileManager.default.fileExists(atPath: AppPaths.python.path) else {
            throw TranscriberError.notInstalled
        }
        if process?.isRunning != true { try start() }
        if loadedModelID == model.id { return }
        _ = try await send(["cmd": "load", "kind": model.backend, "path": model.localDirectory.path])
        loadedModelID = model.id
    }

    /// Transcribes 16 kHz mono float samples.
    func transcribe(_ samples: [Float]) async throws -> String {
        if let native {
            return await Task.detached(priority: .userInitiated) { native.transcribe(samples) }.value
        }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("sagartan-\(UUID().uuidString).f32")
        let data = samples.withUnsafeBufferPointer { Data(buffer: $0) }
        try data.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let reply = try await send(["cmd": "transcribe", "audio": url.path])
        return reply["text"] as? String ?? ""
    }

    func stop() {
        native = nil
        nativeModelID = nil
        process?.terminate()
        process = nil
        loadedModelID = nil
    }

    // MARK: Process plumbing

    private func start() throws {
        guard let script = Bundle.main.url(forResource: "sagartan_helper", withExtension: "py") else {
            throw TranscriberError.helperMissing
        }
        let p = Process()
        p.executableURL = AppPaths.python
        p.arguments = ["-u", script.path]
        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        p.environment = env

        let inPipe = Pipe(), outPipe = Pipe()
        p.standardInput = inPipe
        p.standardOutput = outPipe
        p.standardError = FileHandle.standardError

        outPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let chunk = handle.availableData
            Task { @MainActor in self?.receive(chunk) }
        }
        p.terminationHandler = { [weak self] _ in
            Task { @MainActor in self?.helperExited() }
        }
        try p.run()
        process = p
        stdin = inPipe.fileHandleForWriting
        loadedModelID = nil
    }

    private func send(_ message: [String: Any]) async throws -> [String: Any] {
        guard let stdin else { throw TranscriberError.helperExited }
        nextID += 1
        let id = nextID
        var msg = message
        msg["id"] = id
        var line = try JSONSerialization.data(withJSONObject: msg)
        line.append(0x0A)
        return try await withCheckedThrowingContinuation { cont in
            pending[id] = cont
            do {
                try stdin.write(contentsOf: line)
            } catch {
                pending[id] = nil
                cont.resume(throwing: error)
            }
        }
    }

    private func receive(_ chunk: Data) {
        guard !chunk.isEmpty else { return }
        buffer.append(chunk)
        while let nl = buffer.firstIndex(of: 0x0A) {
            let line = buffer[buffer.startIndex..<nl]
            buffer.removeSubrange(buffer.startIndex...nl)
            guard let obj = try? JSONSerialization.jsonObject(with: line) as? [String: Any],
                  let id = obj["id"] as? Int,
                  let cont = pending.removeValue(forKey: id)
            else { continue }
            if obj["ok"] as? Bool == true {
                cont.resume(returning: obj)
            } else {
                cont.resume(throwing: TranscriberError.failed(obj["error"] as? String ?? "Unknown error"))
            }
        }
    }

    private func helperExited() {
        process = nil
        stdin = nil
        loadedModelID = nil
        buffer.removeAll()
        let waiting = pending
        pending.removeAll()
        for cont in waiting.values { cont.resume(throwing: TranscriberError.helperExited) }
    }
}
