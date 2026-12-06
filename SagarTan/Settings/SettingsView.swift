import AVFoundation
import Combine
import SwiftUI

struct SettingsView: View {
    @Bindable var controller: DictationController

    var body: some View {
        Form {
            Section("Models") {
                ForEach(ASRModel.all) { model in
                    ModelRow(model: model, controller: controller)
                }
            }

            Section {
                MicrophonePicker(devices: controller.microphones)
            } header: {
                Text("Microphone")
            } footer: {
                if controller.microphones.isSelectedMissing {
                    Text("The chosen microphone isn't connected, so the system default is used.")
                        .foregroundStyle(.orange)
                }
            }

            Section {
                LabeledContent("Start / insert") {
                    ShortcutRecorder(controller: controller)
                }
            } header: {
                Text("Shortcut")
            } footer: {
                Text("Press once to start dictating, press again to type the text where your cursor is. Esc cancels.")
            }

            Section("Permissions") {
                PermissionsView()
            }
        }
        .formStyle(.grouped)
        .frame(width: 520)
        .fixedSize(horizontal: false, vertical: true)
    }
}

private struct ModelRow: View {
    let model: ASRModel
    var controller: DictationController

    private var manager: ModelManager { controller.models }
    private var ready: Bool { manager.readyIDs.contains(model.id) }

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: controller.selectedModelID == model.id && ready
                  ? "checkmark.circle.fill" : "circle")
                .foregroundStyle(ready ? Color.accentColor : .secondary)
                .font(.title3)
                .onTapGesture { if ready { controller.selectedModelID = model.id } }

            VStack(alignment: .leading, spacing: 3) {
                Text(model.name).font(.headline)
                Text(model.summary).font(.callout).foregroundStyle(.secondary)
                Link("\(model.repo) · \(model.approxSize)",
                     destination: URL(string: "https://huggingface.co/\(model.repo)")!)
                    .font(.caption)
                status
            }
            Spacer()
            actions
        }
        .padding(.vertical, 4)
        .contentShape(Rectangle())
    }

    @ViewBuilder private var status: some View {
        switch manager.phase(model) {
        case let .downloading(p):
            ProgressView(value: p) { Text("Downloading… \(Int(p * 100))%").font(.caption) }
        case let .failed(msg):
            Text(msg).font(.caption).foregroundStyle(.red).textSelection(.enabled)
        case .idle:
            EmptyView()
        }
    }

    @ViewBuilder private var actions: some View {
        if manager.isBusy(model) {
            Button("Cancel") { manager.cancel(model) }
        } else if ready {
            HStack {
                if controller.selectedModelID != model.id {
                    Button("Use") { controller.selectedModelID = model.id }
                }
                Button(role: .destructive) { manager.delete(model) } label: { Image(systemName: "trash") }
                    .help("Delete downloaded files")
            }
        } else {
            Button("Download") { manager.install(model) }
                .onChange(of: manager.readyIDs) { _, ids in
                    if ids.contains(model.id) {
                        if !ids.contains(controller.selectedModelID) { controller.selectedModelID = model.id }
                        controller.preload()
                    }
                }
        }
    }
}

private struct MicrophonePicker: View {
    @Bindable var devices: AudioDevices

    var body: some View {
        Picker("Input", selection: $devices.selectedUID) {
            Text(devices.defaultName.isEmpty ? "System default" : "System default (\(devices.defaultName))")
                .tag(String?.none)
            if !devices.inputs.isEmpty { Divider() }
            ForEach(devices.inputs) { device in
                Text(device.name).tag(Optional(device.uid))
            }
            if devices.isSelectedMissing, let uid = devices.selectedUID {
                Text("Disconnected microphone").tag(Optional(uid))
            }
        }
    }
}

private struct ShortcutRecorder: View {
    var controller: DictationController
    @State private var recording = false
    @State private var peak: NSEvent.ModifierFlags = []
    @State private var monitor: Any?

    var body: some View {
        HStack {
            Button(recording ? (peak.isEmpty ? "Press keys…" : Shortcut(modifiers: peak.rawValue).display)
                             : controller.shortcut.display) {
                recording ? stop() : begin()
            }
            .font(.system(.body, design: .rounded).weight(.semibold))
            .frame(minWidth: 110)
            if controller.shortcut != .default {
                Button("Reset") { controller.shortcut = .default }
            }
        }
        .onDisappear(perform: stop)
    }

    private func begin() {
        recording = true
        peak = []
        controller.pauseHotkey(true)
        monitor = NSEvent.addLocalMonitorForEvents(matching: [.flagsChanged, .keyDown]) { event in
            let flags = event.modifierFlags.intersection(Shortcut.relevant)
            if event.type == .keyDown {
                if event.keyCode == 53, flags.isEmpty { stop(); return nil } // Esc cancels
                guard !flags.isEmpty else { NSSound.beep(); return nil }
                controller.shortcut = Shortcut(modifiers: flags.rawValue, keyCode: event.keyCode,
                                               keyLabel: Shortcut.label(for: event))
                stop()
                return nil
            }
            if flags.isEmpty {
                // All modifiers released: a modifier-only shortcut needs at least two keys.
                if peak.subtracting(.function).rawValue.nonzeroBitCount >= 2 || peak.contains(.function) {
                    controller.shortcut = Shortcut(modifiers: peak.rawValue)
                    stop()
                }
                peak = []
            } else {
                peak.formUnion(flags)
            }
            return nil
        }
    }

    private func stop() {
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil
        recording = false
        controller.pauseHotkey(false)
    }
}

private struct PermissionsView: View {
    @State private var mic = AVCaptureDevice.authorizationStatus(for: .audio)
    @State private var accessibility = TextInserter.hasAccessibility
    private let timer = Timer.publish(every: 1, on: .main, in: .common).autoconnect()

    var body: some View {
        row("Microphone", granted: mic == .authorized,
            detail: "To hear you while you dictate.") {
            if mic == .notDetermined {
                AVCaptureDevice.requestAccess(for: .audio) { _ in }
            } else {
                open("x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")
            }
        }
        row("Accessibility", granted: accessibility,
            detail: "To notice the shortcut in any app and type the text at your cursor.") {
            TextInserter.requestAccessibility()
            open("x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")
        }
        .onReceive(timer) { _ in
            mic = AVCaptureDevice.authorizationStatus(for: .audio)
            accessibility = TextInserter.hasAccessibility
        }
    }

    private func row(_ title: String, granted: Bool, detail: String,
                     action: @escaping () -> Void) -> some View {
        HStack {
            Image(systemName: granted ? "checkmark.circle.fill" : "xmark.circle")
                .foregroundStyle(granted ? .green : .orange)
            VStack(alignment: .leading) {
                Text(title)
                Text(detail).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if !granted { Button("Grant…", action: action) }
        }
    }

    private func open(_ url: String) {
        if let u = URL(string: url) { NSWorkspace.shared.open(u) }
    }
}
