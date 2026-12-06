//
//  SagarTanApp.swift
//  SagarTan
//
//  Created by Htain Lin Shwe on 06/12/2026.
//

import SwiftUI

@main
struct SagarTanApp: App {
    @State private var controller = DictationController()

    var body: some Scene {
        MenuBarExtra {
            MenuContent(controller: controller)
        } label: {
            Image(systemName: controller.state == .listening ? "waveform.circle.fill" : "waveform")
        }

        Window("SagarTan Settings", id: "settings") {
            SettingsView(controller: controller)
        }
        .windowResizability(.contentSize)
        .defaultLaunchBehavior(controller.models.readyIDs.isEmpty ? .presented : .suppressed)

        Window("Transcribe File", id: "transcribe-file") {
            FileTranscriptionView(controller: controller)
        }
        .defaultSize(width: 620, height: 480)
        .defaultLaunchBehavior(.suppressed)
    }
}

private struct MenuContent: View {
    var controller: DictationController
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        Button(controller.state == .listening ? "Stop & Insert" : "Start Dictation") {
            controller.toggle()
        }
        Text("Shortcut: \(controller.shortcut.display)")
        Text("Model: \(controller.selectedModel?.name ?? "none")")
        Button("Transcribe File…") {
            openWindow(id: "transcribe-file")
            NSApp.activate()
        }
        .keyboardShortcut("o")
        Divider()
        Button("Settings…") {
            openWindow(id: "settings")
            NSApp.activate()
        }
        .keyboardShortcut(",")
        Button("Quit SagarTan") { NSApp.terminate(nil) }
            .keyboardShortcut("q")
    }
}
