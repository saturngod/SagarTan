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

        Window("SagarTan", id: "main") {
            MainWindowView(controller: controller)
        }
        .defaultSize(width: 860, height: 600)
        .windowResizability(.contentMinSize)
        .defaultLaunchBehavior(controller.models.readyIDs.isEmpty ? .presented : .suppressed)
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
        Button("Transcribe File…") { show(.transcribe) }
        .keyboardShortcut("o")
        Divider()
        Button("Settings…") { show(.general) }
        .keyboardShortcut(",")
        Button("Quit SagarTan") { NSApp.terminate(nil) }
            .keyboardShortcut("q")
    }

    private func show(_ pane: AppPane) {
        controller.pane = pane
        openWindow(id: "main")
        NSApp.activate()
    }
}
