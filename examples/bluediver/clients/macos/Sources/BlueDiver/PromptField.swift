import AppKit

/// Where instructions are typed. It grows with the text up to `mostLines`, then
/// scrolls. Return sends; Shift-Return and Option-Return start a new line.
@MainActor
final class PromptField: NSScrollView, NSTextViewDelegate {
    private static let mostLines: CGFloat = 12

    var onSubmit: () -> Void = {}
    /// Called when the text changes, after the height has.
    var onEdit: () -> Void = {}

    private let text = PromptTextView(frame: NSRect(x: 0, y: 0, width: 300, height: 20))
    private lazy var height = heightAnchor.constraint(equalToConstant: lineHeight)
    private var lineHeight: CGFloat { ceil(text.layoutManager?.defaultLineHeight(for: Self.font) ?? 18) }
    private static let font = NSFont.systemFont(ofSize: 14)

    var stringValue: String {
        get { text.string }
        set {
            text.string = newValue
            fit()
        }
    }

    var isEnabled: Bool {
        get { text.isEditable }
        set {
            text.isEditable = newValue
            text.isSelectable = newValue
            text.textColor = newValue ? .labelColor : .disabledControlTextColor
        }
    }

    init(placeholder: String) {
        super.init(frame: .zero)
        drawsBackground = false
        borderType = .noBorder
        autohidesScrollers = true
        scrollerStyle = .overlay
        verticalScrollElasticity = .none
        text.placeholder = placeholder
        text.delegate = self
        text.font = Self.font
        text.drawsBackground = false
        text.isRichText = false
        text.allowsUndo = true
        // An instruction must reach the model exactly as it was typed.
        text.isAutomaticQuoteSubstitutionEnabled = false
        text.isAutomaticDashSubstitutionEnabled = false
        text.isAutomaticTextReplacementEnabled = false
        text.textContainerInset = .zero
        text.textContainer?.lineFragmentPadding = 0
        text.textContainer?.widthTracksTextView = true
        text.isVerticallyResizable = true
        text.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: .greatestFiniteMagnitude)
        text.autoresizingMask = [.width]
        text.setAccessibilityLabel("Instruction")
        text.setAccessibilityPlaceholderValue(placeholder)
        documentView = text
        height.isActive = true
    }

    required init?(coder: NSCoder) { fatalError("Use init(placeholder:)") }

    /// Match the height to the text at the current width.
    func fit() {
        guard let layout = text.layoutManager, let container = text.textContainer else { return }
        layout.ensureLayout(for: container)
        let wanted = min(max(lineHeight, ceil(layout.usedRect(for: container).height)), lineHeight * Self.mostLines)
        if height.constant != wanted { height.constant = wanted }
        text.needsDisplay = true
    }

    func textDidChange(_ notification: Notification) {
        fit()
        onEdit()
        text.scrollRangeToVisible(text.selectedRange())
    }

    func textView(_ textView: NSTextView, doCommandBy selector: Selector) -> Bool {
        guard selector == #selector(NSResponder.insertNewline(_:)) else { return false }
        if NSApp.currentEvent?.modifierFlags.contains(.shift) == true { return false }
        onSubmit()
        return true
    }
}

private final class PromptTextView: NSTextView {
    var placeholder = ""

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        guard string.isEmpty, let font else { return }
        placeholder.draw(at: .zero, withAttributes: [.font: font, .foregroundColor: NSColor.placeholderTextColor])
    }

    /// The app has no Edit menu, which is what normally carries these shortcuts.
    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        guard window?.firstResponder === self,
              event.modifierFlags.intersection([.command, .option, .control]) == .command else {
            return super.performKeyEquivalent(with: event)
        }
        switch event.charactersIgnoringModifiers?.lowercased() {
        case "v": pasteAsPlainText(nil)
        case "c": copy(nil)
        case "x": cut(nil)
        case "a": selectAll(nil)
        case "z": event.modifierFlags.contains(.shift) ? undoManager?.redo() : undoManager?.undo()
        default: return super.performKeyEquivalent(with: event)
        }
        return true
    }
}
