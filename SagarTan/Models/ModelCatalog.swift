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
    let approxSize: String

    static let all: [ASRModel] = [
        ASRModel(
            id: "myanmar_asr",
            name: "Myanmar ASR (Conformer)",
            summary: "Small and fast Burmese-only model. Runs natively, nothing else to install.",
            repo: "freococo/myanmar_asr",
            subfolder: "",
            files: ConformerCTC.files,
            approxSize: "95 MB"
        ),
    ]

    static func find(_ id: String) -> ASRModel? { all.first { $0.id == id } }

    func remoteURL(for file: String) -> URL {
        let path = subfolder.isEmpty ? file : "\(subfolder)/\(file)"
        return URL(string: "https://huggingface.co/\(repo)/resolve/main/\(path)")!
    }

    var localDirectory: URL { AppPaths.models.appendingPathComponent(id, isDirectory: true) }

    /// Written once every file is downloaded.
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
}
