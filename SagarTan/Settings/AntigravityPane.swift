import SwiftUI

/// Settings › Antigravity: correct dictated text with the agy CLI before it is inserted.
struct AntigravityPane: View {
    @Bindable var agy: Antigravity

    var body: some View {
        Form {
            Section {
                Toggle(isOn: $agy.isEnabled) {
                    Text("Correct dictation with Antigravity")
                    Text("Fixes misheard words, English names written in Burmese, spacing and punctuation before the text is typed.")
                }
            } footer: {
                if agy.isEnabled, !agy.isOnline {
                    Text("Offline: dictation is typed as transcribed until the Mac is back online.")
                        .foregroundStyle(.orange)
                }
                Text("Your audio stays on this Mac. When this is on, the transcript is sent to Antigravity through the agy app, which adds a few seconds before the text is typed. If agy fails, the text is typed as transcribed.")
            }

            Section {
                LabeledContent("Status") {
                    HStack(spacing: 8) {
                        status
                        Button("Check") { Task { await agy.refresh() } }
                            .buttonStyle(.glass)
                            .disabled(agy.availability == .checking)
                    }
                }
            } header: {
                Text("agy Command Line Tool")
            } footer: {
                if case .missing = agy.availability {
                    Text("Install Antigravity's agy tool and sign in to it once in Terminal, then click Check.")
                } else {
                    Text("Sign in to agy once in Terminal. SagarTan looks for agy on your shell's PATH and in ~/.local/bin, /opt/homebrew/bin and /usr/local/bin.")
                }
            }

            Section {
                if !agy.models.isEmpty {
                    Picker("Model", selection: $agy.modelID) {
                        ForEach(agy.models) { Text($0.label).tag($0.id) }
                        if !agy.models.contains(where: { $0.id == agy.modelID }) {
                            Text(agy.modelID.isEmpty ? "None" : agy.modelID).tag(agy.modelID)
                        }
                    }
                }
                LabeledContent("Model ID") {
                    HStack(spacing: 8) {
                        TextField("Model ID", text: $agy.modelID, prompt: Text("e.g. gemini-…-low"))
                            .labelsHidden()
                            .textFieldStyle(.roundedBorder)
                            .font(.body.monospaced())
                            .frame(maxWidth: 260)
                        if agy.isLoadingModels {
                            ProgressView().controlSize(.small)
                        } else {
                            Button("Refresh", systemImage: "arrow.clockwise") { Task { await agy.loadModels() } }
                                .labelStyle(.iconOnly)
                                .buttonStyle(.glass)
                                .help("Reload the model list from agy")
                        }
                    }
                }
            } header: {
                Text("Model")
            } footer: {
                if let error = agy.modelsError {
                    Label(error, systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                } else {
                    Text("A faster model (such as one marked Low) keeps the wait short. You can also type any model ID agy accepts.")
                }
            }
        }
        .formStyle(.grouped)
        .task {
            if agy.availability == .unknown { await agy.refresh() }
        }
    }

    @ViewBuilder private var status: some View {
        switch agy.availability {
        case .unknown:
            Text("Not checked").foregroundStyle(.secondary)
        case .checking:
            ProgressView().controlSize(.small)
        case let .ready(version, path):
            Label("agy \(version)", systemImage: "checkmark.circle.fill")
                .foregroundStyle(.green)
                .help(path)
        case .missing:
            Label("Not found", systemImage: "xmark.circle.fill")
                .foregroundStyle(.orange)
        case let .failed(message):
            Label(message, systemImage: "exclamationmark.triangle.fill")
                .foregroundStyle(.red)
                .lineLimit(2)
        }
    }
}
