import Foundation

/// The rules that force a confirmation whatever the model flagged, read from
/// `shared/confirm_rules.json`, the file every BlueDiver client applies.
public struct ConfirmRules {
    /// One thing in a chunk that needs a yes.
    struct Risk: Equatable {
        let reason: String
        /// What a remembered yes covers, or `nil` when the user is asked every time.
        let memory: String?
    }

    /// Keys whose yes can be remembered. Others in the rules delete, or send in many apps.
    private static let rememberedKeys: Set = ["return", "shift+return", "cmd+q", "alt+f4"]

    let typed: [NSRegularExpression]
    let keys: Set<String>
    let combos: Set<String>
    let clickNames: [NSRegularExpression]

    /// - Throws: When the file is missing a list or holds a pattern that does not compile.
    public init(json: Data) throws {
        struct File: Decodable {
            let keys: [String]
            let typed_text: [String]
            let key_combos: [String]
            let click_names: [String]
        }
        let file = try JSONDecoder().decode(File.self, from: json)
        func compile(_ patterns: [String]) throws -> [NSRegularExpression] {
            try patterns.map { try NSRegularExpression(pattern: $0, options: .caseInsensitive) }
        }
        typed = try compile(file.typed_text)
        clickNames = try compile(file.click_names)
        keys = Set(file.keys.map(Self.normalize))
        combos = Set(file.key_combos.map(Self.normalize))
    }

    /// Why the chunk needs confirmation, or `nil` when no rule matches.
    ///
    /// - Parameters:
    ///   - typedBefore: The end of the text typed before this chunk. A long
    ///     text arrives in pieces, and a command split over two of them is
    ///     still that command. Clicks and keys in between do not clear it,
    ///     because they may leave the cursor where it was.
    ///   - nameAt: The real name of the control at a point, from the system
    ///     and not from the model, or `nil` when it has none to give.
    public func match(_ actions: [Action], typedBefore: String = "", nameAt: (Int, Int) -> String?) -> String? {
        risks(actions, typedBefore: typedBefore, nameAt: nameAt).first?.reason
    }

    /// Everything in the chunk that a rule matches, in order.
    func risks(_ actions: [Action], typedBefore: String = "", nameAt: (Int, Int) -> String?) -> [Risk] {
        var before = typedBefore
        var risks: [Risk] = []
        for action in actions {
            switch action {
            case let .type(text):
                // On its own too: joined to other text, a word can lose its edge.
                let matched = typed.filter { Self.found($0, in: text) || Self.found($0, in: before + text, past: before.utf16.count) }
                if !matched.isEmpty {
                    let onlyBreaks = matched.allSatisfy { Self.found($0, in: "\n") }
                    risks.append(Risk(reason: "it types text that can send, submit or destroy", memory: onlyBreaks ? "return" : nil))
                }
                before = Self.typedTail(before, [action])
            case let .key(keys):
                let combo = Self.normalize(keys)
                if combos.contains(combo) || !self.keys.isDisjoint(with: combo.split(separator: "+").map(String.init)) {
                    risks.append(Risk(reason: "it presses \(keys)", memory: Self.rememberedKeys.contains(combo) ? combo : nil))
                }
            case let .click(x, y, _, _, _):
                if let name = nameAt(x, y), clickNames.contains(where: { Self.found($0, in: name) }) {
                    risks.append(Risk(reason: "it clicks \u{201C}\(name)\u{201D}", memory: nil))
                }
            default:
                break
            }
        }
        return risks
    }

    /// Names that say yes to whatever is on screen, which is different each time.
    private static let genericNames: Set = [
        "ok", "yes", "confirm", "continue", "next", "done", "apply", "allow", "accept", "agree", "proceed", "replace", "save", "open",
    ]

    /// The risks in a chunk the model flagged. A yes is remembered only for
    /// controls with a telling name and for shortcuts. Return, generic buttons
    /// and typed text are left out: what they do is different each time.
    func flagged(_ actions: [Action], nameAt: (Int, Int) -> String?) -> [Risk] {
        let reason = "the model thinks it is hard to undo"
        let risks: [Risk] = actions.compactMap { action in
            switch action {
            case let .click(x, y, _, _, _):
                let name = (nameAt(x, y) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let telling = !name.isEmpty && !Self.genericNames.contains(name.lowercased())
                return Risk(reason: reason, memory: telling ? "click \(name)" : nil)
            case let .key(keys):
                let combo = Self.normalize(keys)
                return Risk(reason: reason, memory: combo.hasSuffix("return") ? nil : combo)
            case .type, .drag: return Risk(reason: reason, memory: nil)
            case .move, .scroll, .wait, .shown: return nil
            }
        }
        return risks.isEmpty ? [Risk(reason: reason, memory: nil)] : risks
    }

    /// One spelling for a key combination: lowercase, modifiers sorted, `cmd` for the command key.
    public static func normalize(_ combo: String) -> String {
        let names = [
            "command": "cmd", "meta": "cmd", "win": "cmd", "control": "ctrl",
            "option": "alt", "enter": "return", "backspace": "delete",
        ]
        let trimmed = combo.trimmingCharacters(in: .whitespaces).lowercased()
        // The last plus in "cmd++" is the key itself. On a US keyboard it is Shift and =.
        let literalPlus = trimmed == "+" || (trimmed.last == "+" && trimmed.dropLast().last(where: { !$0.isWhitespace }) == "+")
        var parts = trimmed.split(separator: "+")
            .map { $0.trimmingCharacters(in: .whitespaces).lowercased() }
            .filter { !$0.isEmpty }
            .map { names[$0] ?? $0 }
        if literalPlus || parts.last == "plus" {
            if !literalPlus { parts.removeLast() }
            if !parts.contains("shift") { parts.append("shift") }
            parts.append("=")
        } else if parts.last == "equal" || parts.last == "equals" {
            parts[parts.count - 1] = "="
        }
        guard let key = parts.last else { return "" }
        return (Set(parts.dropLast()).sorted() + [key]).joined(separator: "+")
    }

    /// The end of all the text typed so far, for the rules to read the next piece with.
    /// The longest thing they look for is a one-line command.
    static func typedTail(_ before: String, _ actions: [Action]) -> String {
        String(actions.reduce(into: before) { if case let .type(text) = $1 { $0 += text } }.suffix(1000))
    }

    /// Whether a match reaches past the first `length` UTF-16 units.
    private static func found(_ pattern: NSRegularExpression, in text: String, past length: Int) -> Bool {
        pattern.matches(in: text, range: NSRange(text.startIndex..., in: text)).contains { NSMaxRange($0.range) > length }
    }

    private static func found(_ pattern: NSRegularExpression, in text: String) -> Bool {
        pattern.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }
}
