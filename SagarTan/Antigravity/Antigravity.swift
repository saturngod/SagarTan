import Foundation
import Network
import Observation

/// Settings and state for correcting dictated text with the Antigravity CLI before it is inserted.
@Observable
final class Antigravity {
    enum Availability: Equatable {
        case unknown
        case checking
        case ready(version: String, path: String)
        case missing
        case failed(String)
    }

    /// Correct dictation with agy before inserting it.
    var isEnabled: Bool {
        didSet {
            UserDefaults.standard.set(isEnabled, forKey: "agyEnabled")
            if isEnabled, models.isEmpty { Task { await refresh() } }
        }
    }

    /// The agy model ID. Picked from `agy models`, or typed in.
    var modelID: String {
        didSet { UserDefaults.standard.set(modelID, forKey: "agyModel") }
    }

    private(set) var availability: Availability = .unknown
    private(set) var models: [AgyModel] = []
    private(set) var isLoadingModels = false
    private(set) var modelsError: String?

    /// Whether the Mac has a usable network path. agy needs the internet, so correction is skipped offline.
    private(set) var isOnline = true
    @ObservationIgnored private let pathMonitor = NWPathMonitor()

    /// Correction runs only when it is turned on and the Mac is online.
    var shouldCorrect: Bool { isEnabled && isOnline }

    init() {
        isEnabled = UserDefaults.standard.bool(forKey: "agyEnabled")
        modelID = UserDefaults.standard.string(forKey: "agyModel") ?? ""
        pathMonitor.pathUpdateHandler = { [weak self] path in
            let online = path.status == .satisfied
            Task { @MainActor in self?.isOnline = online }
        }
        pathMonitor.start(queue: DispatchQueue(label: "SagarTan.agy.network"))
    }

    deinit { pathMonitor.cancel() }

    /// Checks the binary, then loads the model list.
    func refresh() async {
        await check()
        if case .ready = availability { await loadModels() }
    }

    /// Runs `agy --version`.
    func check() async {
        availability = .checking
        let found = await Task.detached { AgyCLI.locate() }.value
        guard let binary = found else {
            availability = .missing
            return
        }
        do {
            let version = try await AgyCLI.version(binary)
            availability = .ready(version: version, path: binary.path)
        } catch {
            availability = .failed(error.localizedDescription)
        }
    }

    /// Runs `agy models`. Picks the first model if none is chosen yet.
    func loadModels() async {
        isLoadingModels = true
        modelsError = nil
        defer { isLoadingModels = false }
        do {
            guard let binary = await Task.detached(operation: { AgyCLI.locate() }).value else {
                throw AgyError.notInstalled
            }
            let list = try await AgyCLI.models(binary)
            models = list
            if list.isEmpty {
                modelsError = AgyError.modelsUnavailable.localizedDescription
            } else if modelID.trimmingCharacters(in: .whitespaces).isEmpty {
                // Low effort spends far fewer thinking tokens and answers sooner; plenty for fixing text.
                modelID = (list.first { $0.id.hasSuffix("-low") } ?? list[0]).id
            }
        } catch {
            modelsError = error.localizedDescription
        }
    }

    /// Corrects `text` with the chosen model. `preview` gets the streamed reply on the main actor.
    /// Throws `CancellationError` if the calling task is cancelled (agy is killed).
    func correct(_ text: String, preview: @escaping (String) -> Void = { _ in }) async throws -> String {
        guard let binary = await Task.detached(operation: { AgyCLI.locate() }).value else {
            throw AgyError.notInstalled
        }
        return try await AgyCLI.correct(text, model: modelID, binary: binary) { partial in
            Task { @MainActor in preview(partial) }
        }
    }

    /// Corrects subtitle lines (one agy run per call). Loads the model list first if no model is chosen.
    func correctLines(_ lines: [String]) async throws -> [String] {
        if modelID.trimmingCharacters(in: .whitespaces).isEmpty { await refresh() }
        guard let binary = await Task.detached(operation: { AgyCLI.locate() }).value else {
            throw AgyError.notInstalled
        }
        return try await AgyCLI.correctLines(lines, model: modelID, binary: binary)
    }
}
