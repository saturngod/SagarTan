import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// Drop an audio file, get text or SRT subtitles back.
struct FileTranscriptionView: View {
    var controller: DictationController
    @AppStorage("fileTranscriptFormat") private var format: TranscriptFormat = .text
    @State private var isTargeted = false

    private var job: FileTranscription { controller.files }

    var body: some View {
        VStack(spacing: 12) {
            switch job.phase {
            case .idle:
                dropZone
            case .loading, .transcribing:
                progressHeader
                transcript
            case .done:
                resultHeader
                transcript
            case .failed(let message):
                dropZone
                Label(message, systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(.orange)
            }
        }
        .padding()
        .frame(minWidth: 520, minHeight: 380)
        .dropDestination(for: URL.self) { urls, _ in
            guard let url = urls.first(where: Self.isAudio) else { return false }
            controller.transcribeFile(url)
            return true
        } isTargeted: { isTargeted = $0 }
        .overlay {
            if isTargeted && job.phase != .idle {
                RoundedRectangle(cornerRadius: 12).stroke(Color.accentColor, lineWidth: 3).padding(4)
            }
        }
    }

    // MARK: Parts

    private var dropZone: some View {
        VStack(spacing: 14) {
            Image(systemName: "waveform.badge.plus")
                .font(.system(size: 44))
                .foregroundStyle(isTargeted ? Color.accentColor : .secondary)
            Text("Drop an audio file here")
                .font(.title3.weight(.medium))
            Text("MP3, M4A, WAV, AIFF · Model: \(controller.selectedModel?.name ?? "none")")
                .font(.callout)
                .foregroundStyle(.secondary)
            Button("Choose File…", action: chooseFile)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background {
            RoundedRectangle(cornerRadius: 12)
                .strokeBorder(isTargeted ? Color.accentColor : .secondary.opacity(0.4),
                              style: StrokeStyle(lineWidth: 2, dash: [8, 6]))
                .background(isTargeted ? Color.accentColor.opacity(0.08) : .clear,
                            in: RoundedRectangle(cornerRadius: 12))
        }
    }

    private var progressHeader: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(job.fileURL?.lastPathComponent ?? "")
                    .font(.headline)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer()
                Button("Cancel") { job.cancel() }
            }
            if job.phase == .loading {
                ProgressView().progressViewStyle(.linear)
                Text("Loading audio and model…").font(.caption).foregroundStyle(.secondary)
            } else {
                ProgressView(value: job.progress)
                Text("Transcribing · \(Int(job.progress * 100))% of \(Self.clock(job.duration))")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private var resultHeader: some View {
        HStack {
            Text(job.fileURL?.lastPathComponent ?? "")
                .font(.headline)
                .lineLimit(1)
                .truncationMode(.middle)
            Spacer()
            Picker("Format", selection: $format) {
                ForEach(TranscriptFormat.allCases) { Text($0.label).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .fixedSize()
            Button("Copy", systemImage: "doc.on.doc", action: copy)
            Button("Save…", systemImage: "square.and.arrow.down", action: save)
            Button("New", systemImage: "plus") { job.reset() }
        }
    }

    private var transcript: some View {
        ScrollView {
            Text(output.isEmpty ? " " : output)
                .font(format == .srt ? .body.monospaced() : .body)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
        }
        .background(.background, in: RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(.separator))
    }

    private var output: String { format.render(job.segments) }

    // MARK: Actions

    private func chooseFile() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.audio]
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        controller.transcribeFile(url)
    }

    private func copy() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(output, forType: .string)
    }

    private func save() {
        let panel = NSSavePanel()
        let base = job.fileURL?.deletingPathExtension().lastPathComponent ?? "Transcript"
        panel.nameFieldStringValue = "\(base).\(format.fileExtension)"
        panel.allowedContentTypes = [UTType(filenameExtension: format.fileExtension) ?? .plainText]
        if let folder = job.fileURL?.deletingLastPathComponent() { panel.directoryURL = folder }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try output.write(to: url, atomically: true, encoding: .utf8)
        } catch {
            NSAlert(error: error).runModal()
        }
    }

    private static func isAudio(_ url: URL) -> Bool {
        guard url.isFileURL, let type = UTType(filenameExtension: url.pathExtension) else { return false }
        return type.conforms(to: .audio) || type.conforms(to: .audiovisualContent)
    }

    private static func clock(_ seconds: Double) -> String {
        let s = Int(seconds.rounded())
        return s >= 3600 ? String(format: "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60)
                         : String(format: "%d:%02d", s / 60, s % 60)
    }
}
