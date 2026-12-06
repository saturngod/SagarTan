import Foundation

/// A speech model the user can download from Hugging Face.
struct ASRModel: Identifiable, Hashable {
    let id: String
    let name: String
    let summary: String
    let repo: String
    /// Folder inside the repo the files live in ("" for the root).
    let subfolder: String
    let files: [String]
    /// Which backend in sagartan_helper.py runs it.
    let backend: String
    /// pip packages the backend needs.
    let packages: [String]
    let approxSize: String

    static let all: [ASRModel] = [
        ASRModel(
            id: "myanmar_asr",
            name: "Myanmar ASR (Conformer)",
            summary: "Small and fast Burmese-only model. Good for live preview.",
            repo: "freococo/myanmar_asr",
            subfolder: "",
            files: ["model.safetensors", "model.py", "config.json", "vocab.json",
                    "cmvn.json", "preprocessor_config.json"],
            backend: "conformer",
            packages: ["numpy", "torch", "torchaudio", "safetensors"],
            approxSize: "95 MB"
        ),
        ASRModel(
            id: "raj-1.7b",
            name: "Raj 1.7B (Qwen3-ASR, MLX)",
            summary: "Larger Burmese + English model. More accurate, slower. Apple Silicon only.",
            repo: "aungzaythant/Raj-1.7B",
            subfolder: "mlx",
            files: ["added_tokens.json", "chat_template.json", "config.json", "generation_config.json",
                    "merges.txt", "model.safetensors", "preprocessor_config.json", "release.json",
                    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"],
            backend: "raj",
            packages: ["numpy", "mlx-qwen3-asr==0.4.4"],
            approxSize: "2.5 GB"
        ),
    ]

    static func find(_ id: String) -> ASRModel? { all.first { $0.id == id } }

    func remoteURL(for file: String) -> URL {
        let path = subfolder.isEmpty ? file : "\(subfolder)/\(file)"
        return URL(string: "https://huggingface.co/\(repo)/resolve/main/\(path)")!
    }

    var localDirectory: URL { AppPaths.models.appendingPathComponent(id, isDirectory: true) }

    /// Written once every file is downloaded and the Python packages are installed.
    var readyMarker: URL { localDirectory.appendingPathComponent(".ready") }

    var isReady: Bool { FileManager.default.fileExists(atPath: readyMarker.path) }
}

enum AppPaths {
    static let support: URL = {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let dir = base.appendingPathComponent("SagarTan", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }()

    static var models: URL { support.appendingPathComponent("models", isDirectory: true) }
    static var venv: URL { support.appendingPathComponent("venv", isDirectory: true) }
    static var python: URL { venv.appendingPathComponent("bin/python") }
}
