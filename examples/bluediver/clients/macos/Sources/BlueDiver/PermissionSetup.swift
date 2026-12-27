import AppKit

/// The panel's list of permissions. Each button opens the guide on that one.
@MainActor
final class PermissionSetup: NSStackView {
    private let screen = PanelStyle.button("Allow\u{2026}", size: .small)
    private let control = PanelStyle.button("Allow\u{2026}", size: .small)
    private let screenAllowed = PanelStyle.label("✓ Allowed", size: 12, color: .secondaryLabelColor)
    private let controlAllowed = PanelStyle.label("✓ Allowed", size: 12, color: .secondaryLabelColor)
    private let bundleURL = Bundle.main.bundleURL
    let guide = PermissionGuide()

    init(target: AnyObject, check: Selector) {
        super.init(frame: .zero)
        orientation = .vertical
        alignment = .leading
        spacing = 10

        addRow(Permission.control.title, detail: "Use the pointer and keyboard",
               symbol: "cursorarrow", button: control, allowed: controlAllowed, action: #selector(openControl))
        addRow(Permission.screen.title, detail: "Share the main display",
               symbol: "display", button: screen, allowed: screenAllowed, action: #selector(openScreen))

        let reveal = PanelStyle.button("Show in Finder", size: .small)
        reveal.target = self
        reveal.action = #selector(self.reveal)
        let recheck = PanelStyle.button("Check again", size: .small)
        recheck.target = target
        recheck.action = check
        addFullWidth(NSStackView(views: [NSView(), reveal, recheck]))
    }

    required init?(coder: NSCoder) { fatalError("Use init(target:check:)") }

    private func addRow(_ title: String, detail: String, symbol: String,
                        button: NSButton, allowed: NSTextField, action: Selector) {
        button.target = self
        button.action = action
        button.setAccessibilityLabel("Allow " + title)
        allowed.setAccessibilityLabel(title + " allowed")
        let icon = NSImageView()
        icon.image = PanelStyle.symbol(symbol, size: 14)
        icon.contentTintColor = .secondaryLabelColor
        icon.widthAnchor.constraint(equalToConstant: 22).isActive = true
        icon.setAccessibilityElement(false)
        let labels = PanelStyle.column([
            PanelStyle.label(title, size: 13, weight: .medium),
            PanelStyle.label(detail, size: 11, color: .secondaryLabelColor),
        ], spacing: 3)
        let row = NSStackView(views: [icon, labels, NSView(), button, allowed])
        row.alignment = .centerY
        row.spacing = 8
        addFullWidth(row)
    }

    private func addFullWidth(_ view: NSView) {
        addArrangedSubview(view)
        view.widthAnchor.constraint(equalTo: widthAnchor).isActive = true
    }

    func update(canSee: Bool, canControl: Bool) {
        screen.isHidden = canSee
        screenAllowed.isHidden = !canSee
        control.isHidden = canControl
        controlAllowed.isHidden = !canControl
        isHidden = canSee && canControl
        if isHidden { guide.stop() }
    }

    @objc private func reveal() {
        NSWorkspace.shared.activateFileViewerSelecting([bundleURL])
    }

    @objc private func openScreen() { guide.start(.screen) }
    @objc private func openControl() { guide.start(.control) }
}
