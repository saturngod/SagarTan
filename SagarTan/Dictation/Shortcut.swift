import AppKit
import Carbon.HIToolbox

/// A global shortcut: either modifiers alone (default ⌥⌘) or modifiers plus a key.
struct Shortcut: Codable, Equatable {
    var modifiers: UInt
    var keyCode: UInt16?
    var keyLabel: String?

    static let relevant: NSEvent.ModifierFlags = [.command, .option, .control, .shift, .function]
    static let `default` = Shortcut(modifiers: NSEvent.ModifierFlags([.option, .command]).rawValue)

    var flags: NSEvent.ModifierFlags { NSEvent.ModifierFlags(rawValue: modifiers) }

    var display: String {
        var s = ""
        if flags.contains(.function) { s += "fn " }
        if flags.contains(.control) { s += "⌃" }
        if flags.contains(.option) { s += "⌥" }
        if flags.contains(.shift) { s += "⇧" }
        if flags.contains(.command) { s += "⌘" }
        if let keyLabel { s += keyLabel }
        return s.isEmpty ? "None" : s
    }

    static func label(for event: NSEvent) -> String {
        switch Int(event.keyCode) {
        case kVK_Space: "Space"
        case kVK_Return: "↩"
        case kVK_Tab: "⇥"
        case kVK_Escape: "⎋"
        case kVK_Delete: "⌫"
        default:
            if let n = functionKeys[Int(event.keyCode)] { "F\(n)" }
            else { event.charactersIgnoringModifiers?.uppercased() ?? "#\(event.keyCode)" }
        }
    }

    private static let functionKeys: [Int: Int] = [
        kVK_F1: 1, kVK_F2: 2, kVK_F3: 3, kVK_F4: 4, kVK_F5: 5, kVK_F6: 6,
        kVK_F7: 7, kVK_F8: 8, kVK_F9: 9, kVK_F10: 10, kVK_F11: 11, kVK_F12: 12,
    ]
}

/// Watches every key event system-wide and fires when the shortcut is used.
/// Needs Accessibility permission to see events in other apps.
final class HotkeyMonitor {
    var shortcut: Shortcut = .default
    var isPaused = false
    var onTrigger: () -> Void = {}
    var onEscape: () -> Void = {}

    private var monitors: [Any] = []
    private var armed = false
    private var lastFlags: NSEvent.ModifierFlags = []

    func start() {
        stop()
        let mask: NSEvent.EventTypeMask = [.flagsChanged, .keyDown]
        if let global = NSEvent.addGlobalMonitorForEvents(matching: mask, handler: { [weak self] e in
            self?.handle(e)
        }) { monitors.append(global) }
        if let local = NSEvent.addLocalMonitorForEvents(matching: mask, handler: { [weak self] e in
            self?.handle(e)
            return e
        }) { monitors.append(local) }
    }

    func stop() {
        monitors.forEach(NSEvent.removeMonitor)
        monitors.removeAll()
    }

    private func handle(_ event: NSEvent) {
        guard !isPaused else { return }
        let flags = event.modifierFlags.intersection(Shortcut.relevant)

        if event.type == .keyDown {
            if event.keyCode == UInt16(kVK_Escape) { onEscape() }
            armed = false
            if let code = shortcut.keyCode, code == event.keyCode,
               flags == shortcut.flags, !event.isARepeat {
                onTrigger()
            }
            return
        }

        // flagsChanged: modifier-only shortcuts fire when the combo is released
        // without any other key in between, so ⌥⌘+key shortcuts in other apps still work.
        guard shortcut.keyCode == nil, !shortcut.flags.isEmpty else { return }
        defer { lastFlags = flags }
        if flags == shortcut.flags {
            armed = true
        } else if armed, lastFlags == shortcut.flags, shortcut.flags.isSuperset(of: flags) {
            armed = false
            onTrigger()
        } else {
            armed = false
        }
    }
}
