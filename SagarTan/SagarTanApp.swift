//
//  SagarTanApp.swift
//  SagarTan
//
//  Created by Htain Lin Shwe on 06/12/2026.
//

import SwiftUI

@main
struct SagarTanApp: App {
    @NSApplicationDelegateAdaptor private var appDelegate: AppDelegate
    @State private var controller = DictationController()

    var body: some Scene {
        MenuBarExtra {
            MenuContent(controller: controller)
        } label: {
            MenuBarIcon(controller: controller)
        }

        Window("SagarTan", id: "main") {
            MainWindowView(controller: controller)
        }
        .defaultSize(width: 860, height: 600)
        .windowResizability(.contentMinSize)
        // Every launch is the user opening the app (there is no login item), so show the window:
        // the menu-bar icon alone can be hidden behind the notch, by a menu-bar manager, or by
        // System Settings › Menu Bar, and then the app looked like it did nothing.
        .defaultLaunchBehavior(.presented)
    }
}

/// Opening the app again while it runs (Finder, Launchpad, Spotlight) shows the main window.
/// SwiftUI does nothing for a menu-bar app with no open window, so handle reopen here.
final class AppDelegate: NSObject, NSApplicationDelegate {
    /// Set by SwiftUI views, which hold the scene's `openWindow`.
    static var showMain: (() -> Void)?

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        Self.showMain?()
        return true
    }
}

/// The status-item image. Its view is alive for the app's whole life, so it registers
/// `AppDelegate.showMain` even when the main window has never been opened.
private struct MenuBarIcon: View {
    var controller: DictationController
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        Image(systemName: controller.state == .listening ? "waveform.circle.fill" : "waveform")
            .onAppear {
                AppDelegate.showMain = {
                    openWindow(id: "main")
                    NSApp.activate()
                }
            }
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
