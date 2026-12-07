import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// Drop an audio or video file, check and fix the transcript line by line, export it as text or SRT subtitles.
///
/// Layout follows the HIG for macOS 26: actions live in the window toolbar (drawn as Liquid Glass by the
/// system), the transcript is plain content, and glass is used only for controls floating above it.
struct FileTranscriptionView: View {
    @Bindable var controller: DictationController
    @AppStorage("fileTranscriptFormat") private var format: TranscriptFormat = .srt
    @State private var isTargeted = false
    @State private var isImporting = false
    @State private var player = SegmentPlayer()
    @State private var notice: String?
    @State private var noticeTask: Task<Void, Never>?
    /// Set when the model changes under a finished transcript, to offer running it again.
    @State private var rerunModel: ASRModel?
    @State private var correctionError: String?

    private var job: FileTranscription { controller.files }
    private var readyModels: [ASRModel] { ASRModel.all.filter { controller.models.readyIDs.contains($0.id) } }
    /// Picker binding that shows the effective model even if the saved one was deleted.
    /// Changing it under an existing transcript asks whether to transcribe the file again.
    private var fileModelSelection: Binding<String> {
        Binding(get: { controller.fileModel?.id ?? "" }, set: { id in
            guard id != controller.fileModel?.id else { return }
            controller.fileModelID = id
            if canRerun, let model = controller.fileModel { rerunModel = model }
        })
    }

    /// A file is open, idle, and was last transcribed with a different model than the picker shows.
    private var canRerun: Bool {
        guard job.fileURL != nil, !job.isBusy, !job.isCorrecting, job.phase != .idle else { return false }
        return job.model?.id != controller.fileModel?.id
    }

    private var hasTranscript: Bool { job.segments.contains { !$0.text.isEmpty } }

    var body: some View {
        content
            .navigationTitle(job.fileURL?.lastPathComponent ?? "Transcribe File")
            .navigationSubtitle(subtitle)
            .toolbar { toolbar }
            .safeAreaInset(edge: .bottom, spacing: 0) {
                if job.phase != .idle, !isFailed { statusBar }
            }
            .overlay { if isTargeted { dropOverlay } }
            .dropDestination(for: URL.self) { urls, _ in
                guard let url = urls.first(where: Self.isMedia) else { return false }
                open(url)
                return true
            } isTargeted: { targeted in
                withAnimation(.snappy(duration: 0.2)) { isTargeted = targeted }
            }
            .fileImporter(isPresented: $isImporting, allowedContentTypes: [.audio, .movie]) { result in
                if case .success(let url) = result { open(url) }
            }
            .onDisappear { player.stop() }
            .alert("Couldn't Fix Text", isPresented: correctionErrorPresented) {
                Button("Open Antigravity Settings") { controller.pane = .antigravity }
                Button("OK", role: .cancel) {}
            } message: {
                Text(correctionError ?? "")
            }
            .confirmationDialog(rerunTitle, isPresented: rerunPresented, titleVisibility: .visible) {
                Button("Transcribe Again", action: rerun)
                    .keyboardShortcut(.defaultAction)
                Button("Not Now", role: .cancel) {}
            } message: {
                Text(hasTranscript
                     ? "This replaces the current transcript, including any edits you made."
                     : "The file will be transcribed from the start.")
            }
    }

    // MARK: Content

    @ViewBuilder private var content: some View {
        switch job.phase {
        case .idle:
            emptyState
        case .failed(let message):
            ContentUnavailableView {
                Label("Couldn't Transcribe", systemImage: "exclamationmark.triangle")
            } description: {
                Text(message)
            } actions: {
                chooseButton("Choose Another File…")
            }
        case .loading:
            ProgressView("Preparing \(job.fileURL?.lastPathComponent ?? "audio")…")
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        case .transcribing, .done:
            if job.phase == .done && !hasTranscript {
                ContentUnavailableView {
                    Label("No Speech Found", systemImage: "waveform.slash")
                } description: {
                    Text("The model didn't hear any words in this file. Try another model or file.")
                } actions: {
                    chooseButton("Choose Another File…")
                }
            } else {
                segmentList
            }
        }
    }

    private var emptyState: some View {
        VStack(spacing: 18) {
            Image(systemName: "waveform.badge.plus")
                .font(.system(size: 56, weight: .light))
                .symbolRenderingMode(.hierarchical)
                .foregroundStyle(.tint)
                .symbolEffect(.bounce, value: isTargeted)
            VStack(spacing: 6) {
                Text("Drop an Audio or Video File")
                    .font(.title2.weight(.semibold))
                Text("Transcribe MP3, M4A, WAV, MP4, MOV or M4V into text or SRT subtitles.")
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
            }
            if readyModels.isEmpty {
                Button("Download a Model…", systemImage: "arrow.down.circle", action: openSettings)
                    .buttonStyle(.glassProminent)
                    .controlSize(.large)
            } else {
                chooseButton("Choose File…")
                    .keyboardShortcut("o")
                modelPicker
                    .fixedSize()
                    .padding(.top, 4)
            }
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background {
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(.quaternary, style: StrokeStyle(lineWidth: 1.5, dash: [7, 5]))
                .padding(20)
        }
    }

    private var segmentList: some View {
        @Bindable var job = job
        return ScrollViewReader { proxy in
            List {
                ForEach($job.segments) { $segment in
                    SegmentRow(segment: $segment,
                               isPlaying: player.playingID == segment.id,
                               play: { play(segment) })
                        .id(segment.id)
                }
            }
            .listStyle(.inset)
            .alternatingRowBackgrounds()
            .onChange(of: job.segments.count) {
                guard job.isBusy, let last = job.segments.last else { return }
                withAnimation { proxy.scrollTo(last.id, anchor: .bottom) }
            }
        }
    }

    // MARK: Floating glass

    private var statusBar: some View {
        HStack(spacing: 12) {
            if let notice {
                Label(notice, systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.green)
                    .transition(.blurReplace)
            } else {
                switch job.phase {
                case _ where job.isCorrecting:
                    ProgressView(value: job.correctionProgress)
                        .frame(width: 160)
                        .accessibilityLabel("Antigravity correction progress")
                    Text("Fixing text with Antigravity…")
                case .loading:
                    ProgressView().controlSize(.small)
                    Text("Loading audio and model…")
                case .transcribing:
                    ProgressView(value: job.progress)
                        .frame(width: 160)
                        .accessibilityLabel("Transcription progress")
                    Text(job.progress, format: .percent.precision(.fractionLength(0)))
                        .monospacedDigit()
                    if let remaining = job.remaining {
                        Text("About \(Self.clock(remaining)) left")
                            .foregroundStyle(.secondary)
                    }
                default:
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                    Text("\(job.segments.count) segments · \(Self.clock(job.duration))")
                }
            }
            if job.isCorrecting {
                Button("Stop", systemImage: "stop.fill") { job.cancelCorrection() }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
                    .help("Stop fixing and keep what's done")
            } else if job.isBusy {
                Button("Stop", systemImage: "stop.fill") { job.cancel() }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
                    .help("Stop transcribing and keep what's done")
            }
        }
        .font(.callout)
        .padding(.horizontal, 18)
        .padding(.vertical, 10)
        .glassEffect(.regular, in: .capsule)
        .padding(.bottom, 14)
        .animation(.snappy, value: notice)
    }

    private var dropOverlay: some View {
        Label("Drop to Transcribe", systemImage: "arrow.down.doc")
            .font(.title3.weight(.semibold))
            .padding(.horizontal, 24)
            .padding(.vertical, 14)
            .glassEffect(.regular.tint(.accentColor.opacity(0.25)), in: .capsule)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color.accentColor.opacity(0.06))
            .overlay {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(Color.accentColor, lineWidth: 2)
                    .padding(8)
            }
            .allowsHitTesting(false)
            .transition(.opacity)
    }

    // MARK: Toolbar

    @ToolbarContentBuilder private var toolbar: some ToolbarContent {
        ToolbarItem(placement: .navigation) {
            if readyModels.isEmpty {
                Button("Download a Model…", systemImage: "arrow.down.circle", action: openSettings)
            } else {
                modelPicker
            }
        }

        if job.phase != .idle {
            ToolbarItemGroup(placement: .primaryAction) {
                Menu {
                    ForEach(TranscriptFormat.allCases) { option in
                        Button("Copy as \(option.label)") { copy(option) }
                    }
                } label: {
                    Label("Copy", systemImage: "doc.on.doc")
                } primaryAction: {
                    copy(format)
                }
                .help("Copy as \(format.label)")
                .disabled(!hasTranscript)

                Menu {
                    ForEach(TranscriptFormat.allCases) { option in
                        Button("Save as \(option.label)…") { save(option) }
                    }
                } label: {
                    Label("Save", systemImage: "square.and.arrow.down")
                } primaryAction: {
                    save(format)
                }
                .help("Save as \(format.label)")
                .disabled(!hasTranscript)
            }

            ToolbarItem(placement: .primaryAction) {
                Menu {
                    Button("Fix Text with Antigravity", systemImage: "sparkles", action: correct)
                    Button("Restore Original Text", systemImage: "arrow.uturn.backward") {
                        job.restoreOriginalText()
                        flash("Restored original text")
                    }
                    .disabled(job.textBeforeCorrection == nil || job.isCorrecting)
                    Divider()
                    Button("Antigravity Settings…") { controller.pane = .antigravity }
                } label: {
                    Label("Fix Text", systemImage: "sparkles")
                } primaryAction: {
                    correct()
                }
                .help(controller.agy.isOnline
                      ? "Fix recognition mistakes with Antigravity"
                      : "Antigravity needs an internet connection")
                .disabled(!hasTranscript || job.isBusy || job.isCorrecting || !controller.agy.isOnline)
            }

            if canRerun, let model = controller.fileModel {
                ToolbarItem(placement: .primaryAction) {
                    Button("Transcribe Again", systemImage: "arrow.clockwise", action: rerun)
                        .keyboardShortcut("r")
                        .help("Transcribe this file again with \(model.name)")
                }
            }

            ToolbarSpacer(.fixed)

            ToolbarItem(placement: .primaryAction) {
                Button("New Transcription", systemImage: "plus") {
                    player.stop()
                    job.reset()
                }
                .keyboardShortcut("n")
                .help("Start over with another file")
            }
        }
    }

    // MARK: Actions

    private var isFailed: Bool {
        if case .failed = job.phase { return true }
        return false
    }

    private var rerunTitle: String {
        "Transcribe again with \(rerunModel?.name ?? "this model")?"
    }

    private var rerunPresented: Binding<Bool> {
        Binding(get: { rerunModel != nil }, set: { if !$0 { rerunModel = nil } })
    }

    private var correctionErrorPresented: Binding<Bool> {
        Binding(get: { correctionError != nil }, set: { if !$0 { correctionError = nil } })
    }

    /// Fixes the transcript with Antigravity. Only ever runs from this button, never on its own.
    private func correct() {
        job.startCorrection(with: controller.agy) { result in
            switch result {
            case .success(0): flash("No changes needed")
            case .success(let count): flash("Fixed \(count) \(count == 1 ? "segment" : "segments")")
            case .failure(let error): correctionError = error.localizedDescription
            }
        }
    }

    private func rerun() {
        rerunModel = nil
        guard let url = job.fileURL else { return }
        open(url)
    }

    /// Names the model that made the transcript on screen, not just the picker's choice.
    private var subtitle: String {
        let model = (job.model ?? controller.fileModel)?.name ?? "No model"
        return job.duration > 0 ? "\(Self.clock(job.duration)) · \(model)" : model
    }

    private var modelPicker: some View {
        Picker("Model", selection: fileModelSelection) {
            ForEach(readyModels) { Text($0.name).tag($0.id) }
        }
        .pickerStyle(.menu)
        .disabled(job.isBusy || job.isCorrecting)
        .help("Speech model for transcribing files. Dictation keeps its own model.")
    }

    private func chooseButton(_ title: String) -> some View {
        Button(title, systemImage: "folder") { isImporting = true }
            .buttonStyle(.glassProminent)
            .controlSize(.large)
    }

    private func open(_ url: URL) {
        player.stop()
        controller.transcribeFile(url)
    }

    private func play(_ segment: TranscriptSegment) {
        guard let url = job.fileURL else { return }
        player.toggle(segment, in: url)
    }

    private func openSettings() {
        controller.pane = .models
    }

    private func copy(_ option: TranscriptFormat) {
        format = option
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(option.render(job.segments), forType: .string)
        flash("Copied as \(option.label)")
    }

    private func save(_ option: TranscriptFormat) {
        format = option
        let panel = NSSavePanel()
        let base = job.fileURL?.deletingPathExtension().lastPathComponent ?? "Transcript"
        panel.nameFieldStringValue = "\(base).\(option.fileExtension)"
        panel.allowedContentTypes = [UTType(filenameExtension: option.fileExtension) ?? .plainText]
        panel.directoryURL = job.fileURL?.deletingLastPathComponent()
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try option.render(job.segments).write(to: url, atomically: true, encoding: .utf8)
            flash("Saved \(url.lastPathComponent)")
        } catch {
            NSAlert(error: error).runModal()
        }
    }

    private func flash(_ message: String) {
        noticeTask?.cancel()
        notice = message
        noticeTask = Task {
            try? await Task.sleep(for: .seconds(2))
            guard !Task.isCancelled else { return }
            notice = nil
        }
    }

    private static func isMedia(_ url: URL) -> Bool {
        guard url.isFileURL, let type = UTType(filenameExtension: url.pathExtension) else { return false }
        return type.conforms(to: .audio) || type.conforms(to: .audiovisualContent)
    }

    static func clock(_ seconds: Double) -> String {
        let s = Int(seconds.rounded())
        return s >= 3600 ? String(format: "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60)
                         : String(format: "%d:%02d", s / 60, s % 60)
    }
}

/// One subtitle line: play it, see when it is, fix its text.
private struct SegmentRow: View {
    @Binding var segment: TranscriptSegment
    let isPlaying: Bool
    let play: () -> Void

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Button(action: play) {
                Image(systemName: isPlaying ? "stop.circle.fill" : "play.circle")
                    .font(.title3)
                    .contentTransition(.symbolEffect(.replace))
                    .foregroundStyle(isPlaying ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
            }
            .buttonStyle(.borderless)
            .help(isPlaying ? "Stop" : "Play this segment")
            .accessibilityLabel(isPlaying ? "Stop" : "Play segment \(segment.id + 1)")

            Text("\(Self.time(segment.start)) – \(Self.time(segment.end))")
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                .frame(width: 104, alignment: .leading)
                .accessibilityLabel("From \(Self.time(segment.start)) to \(Self.time(segment.end))")

            TextField("No speech", text: $segment.text, axis: .vertical)
                .textFieldStyle(.plain)
                .font(.body)
        }
        .padding(.vertical, 4)
    }

    /// `m:ss.t`, compact enough for a column.
    private static func time(_ seconds: Double) -> String {
        let tenths = Int((seconds * 10).rounded())
        return String(format: "%d:%02d.%d", tenths / 600, tenths / 10 % 60, tenths % 10)
    }
}
