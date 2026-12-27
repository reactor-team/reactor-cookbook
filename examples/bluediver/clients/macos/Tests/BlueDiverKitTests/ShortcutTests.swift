import Testing

@testable import BlueDiverKit

@Test func backspaceUsesTheDeleteConfirmationRules() {
    for shortcut in ["cmd+backspace", "cmd+shift+backspace", "command+option+shift+backspace", "shift+backspace"] {
        #expect(rules.match([.key(keys: shortcut)]) { _, _ in nil } != nil)
    }
    #expect(rules.match([.key(keys: "backspace")]) { _, _ in nil } == nil)
}

@Test func plusShortcutsUseShiftAndTheEqualKey() {
    for shortcut in ["cmd++", "Command + +", "cmd+plus", "cmd+shift++", "cmd+shift+equals"] {
        #expect(ConfirmRules.normalize(shortcut) == "cmd+shift+=")
    }
    #expect(ConfirmRules.normalize("+") == "shift+=")
    #expect(ConfirmRules.normalize("cmd+=") == "cmd+=")
    #expect(ConfirmRules.normalize("Command+Shift+Delete") == "cmd+shift+delete")
    #expect(ConfirmRules.normalize("cmd+cmd+delete") == "cmd+delete")
    #expect(ConfirmRules.normalize("option+enter") == "alt+return")
}
