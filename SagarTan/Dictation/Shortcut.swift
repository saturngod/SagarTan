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

    static func label(for event: NSEvent) -> String { label(keyCode: event.keyCode) }

    /// The key's name, from the ASCII-capable layout so a Burmese layout still shows "D", not "ဂ".
    static func label(keyCode: UInt16) -> String {
        switch Int(keyCode) {
        case kVK_Space: return "Space"
        case kVK_Return: return "↩"
        case kVK_Tab: return "⇥"
        case kVK_Escape: return "⎋"
        case kVK_Delete: return "⌫"
        case kVK_ForwardDelete: return "⌦"
        case kVK_LeftArrow: return "←"
        case kVK_RightArrow: return "→"
        case kVK_UpArrow: return "↑"
        case kVK_DownArrow: return "↓"
        case kVK_Home: return "↖"
        case kVK_End: return "↘"
        case kVK_PageUp: return "⇞"
        case kVK_PageDown: return "⇟"
        case kVK_Help: return "Help"
        default: break
        }
        if let n = functionKeys[Int(keyCode)] { return "F\(n)" }
        guard let source = TISCopyCurrentASCIICapableKeyboardLayoutInputSource()?.takeRetainedValue(),
              let ptr = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else { return "#\(keyCode)" }
        let data = Unmanaged<CFData>.fromOpaque(ptr).takeUnretainedValue() as Data
        var deadKeys: UInt32 = 0
        var length = 0
        var chars = [UniChar](repeating: 0, count: 4)
        let status = data.withUnsafeBytes { raw in
            UCKeyTranslate(raw.bindMemory(to: UCKeyboardLayout.self).baseAddress, keyCode,
                           UInt16(kUCKeyActionDisplay), 0, UInt32(LMGetKbdType()),
                           OptionBits(kUCKeyTranslateNoDeadKeysBit), &deadKeys, chars.count, &length, &chars)
        }
        let text = String(utf16CodeUnits: chars, count: length)
        // Keys without a printable character (keypad Clear, Insert, …) translate to control or
        // private-use characters, which would show as nothing.
        guard status == noErr, length > 0,
              text.unicodeScalars.allSatisfy({ !CharacterSet.controlCharacters.contains($0)
                  && !(0xE000...0xF8FF).contains($0.value) && $0 != " " })
        else { return "#\(keyCode)" }
        return text.uppercased()
    }

    /// The same shortcut in the form it's registered with. fn can't be part of a Carbon hot key,
    /// so a key shortcut drops it (otherwise "fn ⌘D" would show but plain ⌘D would fire).
    /// Nil if it can't be used: a key needs ⌘, ⌥, ⌃ or ⇧ (F-keys excepted), or it would take
    /// that key away from every app; modifiers alone need two keys, or fn.
    var normalized: Shortcut? {
        guard let keyCode else {
            let peak = flags.intersection(Self.relevant)
            let enough = peak.subtracting(.function).rawValue.nonzeroBitCount >= 2 || peak.contains(.function)
            return enough ? self : nil
        }
        var copy = self
        copy.modifiers = flags.intersection(Self.relevant).subtracting(.function).rawValue
        guard copy.carbonModifiers != 0 || Self.isFunctionKey(keyCode) else { return nil }
        copy.keyLabel = Self.label(keyCode: keyCode) // older builds labelled arrows, Home, … badly
        return copy
    }

    /// The modifiers in Carbon's form, for `RegisterEventHotKey`. fn has no Carbon equivalent:
    /// it's implied by F-keys and arrows, which register fine without it.
    var carbonModifiers: UInt32 {
        var m = 0
        if flags.contains(.command) { m |= cmdKey }
        if flags.contains(.option) { m |= optionKey }
        if flags.contains(.control) { m |= controlKey }
        if flags.contains(.shift) { m |= shiftKey }
        return UInt32(m)
    }

    /// F-keys, arrows and the navigation block report fn in their flags even when it isn't held.
    static func impliesFunction(_ keyCode: UInt16) -> Bool {
        let nav = [kVK_LeftArrow, kVK_RightArrow, kVK_UpArrow, kVK_DownArrow, kVK_Home, kVK_End,
                   kVK_PageUp, kVK_PageDown, kVK_ForwardDelete, kVK_Help]
        return functionKeys[Int(keyCode)] != nil || nav.contains(Int(keyCode))
    }

    static func isFunctionKey(_ keyCode: UInt16) -> Bool { functionKeys[Int(keyCode)] != nil }

    /// macOS handles these combinations itself before any app's hot key sees them,
    /// so they can never start dictation.
    var isReservedBySystem: Bool {
        guard let code = keyCode.map(Int.init) else { return false }
        let m = carbonModifiers
        // Apple menu and app switcher shortcuts, which aren't in the symbolic hot key list.
        let fixed = [(controlKey | cmdKey, kVK_ANSI_Q), (shiftKey | cmdKey, kVK_ANSI_Q),
                     (optionKey | cmdKey, kVK_Escape), (cmdKey, kVK_Tab), (shiftKey | cmdKey, kVK_Tab)]
        if fixed.contains(where: { UInt32($0.0) == m && $0.1 == code }) { return true }
        // Everything enabled in System Settings › Keyboard › Keyboard Shortcuts
        // (Spotlight, Mission Control, screenshots, input sources, Dock hiding, …).
        var array: Unmanaged<CFArray>?
        guard CopySymbolicHotKeys(&array) == noErr,
              let hotKeys = array?.takeRetainedValue() as? [[String: Any]] else { return false }
        let mask = UInt32(cmdKey | optionKey | controlKey | shiftKey)
        return hotKeys.contains { hotKey in
            (hotKey["kHISymbolicHotKeyEnabled"] as? Bool) == true
                && (hotKey["kHISymbolicHotKeyCode"] as? Int) == code
                && ((hotKey["kHISymbolicHotKeyModifiers"] as? Int).map { UInt32(truncatingIfNeeded: $0) & mask }) == m
        }
    }

    private static let functionKeys: [Int: Int] = [
        kVK_F1: 1, kVK_F2: 2, kVK_F3: 3, kVK_F4: 4, kVK_F5: 5, kVK_F6: 6,
        kVK_F7: 7, kVK_F8: 8, kVK_F9: 9, kVK_F10: 10, kVK_F11: 11, kVK_F12: 12,
        kVK_F13: 13, kVK_F14: 14, kVK_F15: 15, kVK_F16: 16, kVK_F17: 17, kVK_F18: 18,
        kVK_F19: 19, kVK_F20: 20,
    ]
}

/// Fires when the shortcut is used in any app.
///
/// Modifier-only shortcuts (⌥⌘) are watched with NSEvent monitors and fire on release.
/// Shortcuts with a key (⌃⌘D) are registered as Carbon hot keys: an NSEvent monitor never sees a
/// combination another app has registered as its hot key (screenshot and recorder apps often take
/// ⌃⌘ letters), while a shared Carbon registration is told about it too. It also keeps the key
/// from reaching the frontmost app, so ⌘D doesn't also bookmark or duplicate.
final class HotkeyMonitor {
    var shortcut: Shortcut = .default {
        didSet { if shortcut != oldValue { register() } }
    }
    /// While the recorder is open: nothing fires and the hot key is released so the recorder sees it.
    var isPaused = false {
        didSet { if isPaused != oldValue { register() } }
    }
    var onTrigger: () -> Void = {}
    var onEscape: () -> Void = {}

    private var monitors: [Any] = []
    private var armed = false
    private var lastFlags: NSEvent.ModifierFlags = []
    private var handlerRef: EventHandlerRef?
    private var hotKeyRef: EventHotKeyRef?

    func start() {
        stop()
        installHotKeyHandler()
        register()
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
        unregister()
        if let handlerRef { RemoveEventHandler(handlerRef) }
        handlerRef = nil
    }

    // MARK: Carbon hot key (shortcuts with a key)

    private func installHotKeyHandler() {
        var spec = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        let callback: EventHandlerUPP = { _, _, userData in
            guard let userData else { return OSStatus(eventNotHandledErr) }
            let monitor = Unmanaged<HotkeyMonitor>.fromOpaque(userData).takeUnretainedValue()
            MainActor.assumeIsolated { monitor.hotKeyPressed() }
            return noErr
        }
        InstallEventHandler(GetApplicationEventTarget(), callback, 1, &spec,
                            Unmanaged.passUnretained(self).toOpaque(), &handlerRef)
    }

    private func register() {
        unregister()
        guard handlerRef != nil, !isPaused, let code = shortcut.keyCode else { return }
        var ref: EventHotKeyRef?
        let status = Self.registerHotKey(code: code, modifiers: shortcut.carbonModifiers, ref: &ref)
        hotKeyRef = status == noErr ? ref : nil
        if status != noErr { NSLog("SagarTan: couldn't register %@ as a hot key (%d)", shortcut.display, status) }
    }

    /// Not exclusive: if another app also uses this combination, both are told.
    private static func registerHotKey(code: UInt16, modifiers: UInt32, ref: inout EventHotKeyRef?) -> OSStatus {
        RegisterEventHotKey(UInt32(code), modifiers, EventHotKeyID(signature: 0x5347_5442 /* SGTB */, id: 1),
                            GetApplicationEventTarget(), 0, &ref)
    }

    /// Whether macOS accepts this shortcut as a hot key, so the recorder can refuse one that would
    /// never fire. Call it while the monitor is paused, so its own registration isn't in the way.
    static func canRegister(_ shortcut: Shortcut) -> Bool {
        guard let code = shortcut.keyCode else { return true }
        var ref: EventHotKeyRef?
        guard registerHotKey(code: code, modifiers: shortcut.carbonModifiers, ref: &ref) == noErr else { return false }
        if let ref { UnregisterEventHotKey(ref) }
        return true
    }

    private func unregister() {
        if let hotKeyRef { UnregisterEventHotKey(hotKeyRef) }
        hotKeyRef = nil
    }

    private func hotKeyPressed() {
        guard !isPaused, shortcut.keyCode != nil else { return }
        armed = false
        onTrigger()
    }

    // MARK: NSEvent monitors (modifier-only shortcuts, Esc)

    private func handle(_ event: NSEvent) {
        guard !isPaused else { return }
        let flags = event.modifierFlags.intersection(Shortcut.relevant)

        if event.type == .keyDown {
            if event.keyCode == UInt16(kVK_Escape) { onEscape() }
            armed = false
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

