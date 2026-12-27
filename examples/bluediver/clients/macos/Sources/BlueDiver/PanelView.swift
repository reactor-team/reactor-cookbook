import AppKit

enum PanelPhase {
    case setup, checking, ready, connecting, session, working, paused, confirmation, error

    var style: (title: String, symbol: String, tint: NSColor) {
        switch self {
        case .setup: ("Set up BlueDiver", "lock.shield", .secondaryLabelColor)
        case .checking: ("Checking screen access", "display", .secondaryLabelColor)
        case .ready: ("Ready to connect", "checkmark.circle.fill", .systemGreen)
        case .connecting: ("Connecting", "arrow.clockwise", .secondaryLabelColor)
        case .session: ("Session open", "display", .controlAccentColor)
        case .working: ("Working", "cursorarrow.motionlines", .controlAccentColor)
        case .paused: ("Paused", "pause.circle.fill", .systemOrange)
        case .confirmation: ("Approval required", "exclamationmark.triangle.fill", .systemOrange)
        case .error: ("Needs attention", "exclamationmark.circle.fill", .systemRed)
        }
    }
}

@MainActor
enum PanelStyle {
    static func label(_ text: String, size: CGFloat, weight: NSFont.Weight = .regular,
                      color: NSColor = .labelColor) -> NSTextField {
        let label = NSTextField(labelWithString: text)
        label.font = .systemFont(ofSize: size, weight: weight)
        label.textColor = color
        return label
    }

    static func column(_ views: [NSView], spacing: CGFloat) -> NSStackView {
        let stack = NSStackView(views: views)
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = spacing
        return stack
    }

    static func button(_ title: String, size: NSControl.ControlSize = .regular) -> NSButton {
        let button = NSButton(title: title, target: nil, action: nil)
        button.bezelStyle = .rounded
        button.controlSize = size
        return button
    }

    static func symbol(_ name: String, size: CGFloat, weight: NSFont.Weight = .medium) -> NSImage? {
        NSImage(systemSymbolName: name, accessibilityDescription: nil)?
            .withSymbolConfiguration(.init(pointSize: size, weight: weight))
    }

    static func separator() -> NSBox {
        let separator = NSBox()
        separator.boxType = .separator
        return separator
    }
}

/// A button that is exactly as large as its layout says. A standard one is
/// taller, to leave room for a bezel that is not drawn here.
final class IconButton: NSButton {
    override var alignmentRectInsets: NSEdgeInsets { NSEdgeInsets() }
}

/// The panel's content: a line of status, what it means, and the prompt. Native
/// controls let it take the keyboard without activating the app, and keep
/// macOS text editing and accessibility behavior.
@MainActor
final class PanelView: NSVisualEffectView {
    static let width: CGFloat = 400
    private static let inset: CGFloat = 14
    private static let statusWidth = width - 2 * inset

    let instruction = PromptField(placeholder: "What should I do?")
    let go = IconButton()
    /// On while a session should take spoken instructions.
    let listen = IconButton()
    let end = PanelStyle.button("End Session", size: .small)
    let close = IconButton()
    /// A yes to this action from now on, or a plain yes when it cannot be remembered.
    let always = PanelStyle.button("Always Allow")
    let once = PanelStyle.button("Just Once")
    let refuse = PanelStyle.button("Don’t Allow")
    /// Which deployment to use, when there is more than one.
    let model = NSPopUpButton()

    private let statusIcon = NSImageView()
    private let spinner = NSProgressIndicator()
    private let statusTitle = PanelStyle.label("", size: 13, weight: .semibold)
    private let destination: NSTextField
    private let statusDetail = NSTextField(wrappingLabelWithString: "")
    private let approvalDetail = NSTextView(frame: NSRect(x: 0, y: 0, width: statusWidth, height: 24))
    private let approvalScroll = NSScrollView()
    private lazy var approvalHeight = approvalScroll.heightAnchor.constraint(equalToConstant: 24)
    private let approvals = NSStackView()
    private let column: NSStackView
    private let setup: PermissionSetup
    private lazy var composer = makeComposer()

    init(destination: String?, models: [ModelChoice], setup: PermissionSetup) {
        self.setup = setup
        // The project alone is enough here; the tooltip has the full name.
        self.destination = PanelStyle.label(
            destination?.split(separator: "/").last.map(String.init) ?? "", size: 11, color: .tertiaryLabelColor)
        column = PanelStyle.column([], spacing: 10)
        for choice in models {
            model.addItem(withTitle: choice.name)
            model.lastItem?.toolTip = choice.deployment
        }
        super.init(frame: NSRect(x: 0, y: 0, width: Self.width, height: 1))
        material = .popover
        blendingMode = .behindWindow
        state = .active
        self.destination.toolTip = destination

        column.translatesAutoresizingMaskIntoConstraints = false
        addSubview(column)
        for row in [makeStatus(), setup, composer] {
            column.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: column.widthAnchor).isActive = true
        }
        NSLayoutConstraint.activate([
            column.topAnchor.constraint(equalTo: topAnchor, constant: Self.inset),
            column.leadingAnchor.constraint(equalTo: leadingAnchor, constant: Self.inset),
            column.widthAnchor.constraint(equalToConstant: Self.statusWidth),
        ])
        setListening(false)
    }

    required init?(coder: NSCoder) { fatalError("Use init(destination:models:setup:)") }

    var contentHeight: CGFloat {
        layoutSubtreeIfNeeded()
        instruction.fit()
        return ceil(column.fittingSize.height) + 2 * Self.inset
    }

    private func makeStatus() -> NSStackView {
        for view in [statusIcon, spinner] {
            view.widthAnchor.constraint(equalToConstant: 16).isActive = true
            view.heightAnchor.constraint(equalToConstant: 16).isActive = true
            view.setAccessibilityElement(false)
        }
        spinner.style = .spinning
        spinner.controlSize = .small
        spinner.isHidden = true
        statusTitle.setContentCompressionResistancePriority(.required, for: .horizontal)
        destination.lineBreakMode = .byTruncatingMiddle
        destination.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        destination.isHidden = destination.stringValue.isEmpty || model.numberOfItems > 1
        model.isHidden = model.numberOfItems < 2
        model.controlSize = .small
        model.font = .systemFont(ofSize: 11)
        model.isBordered = false
        model.setAccessibilityLabel("Model")
        Self.icon(close, "xmark", size: 10, label: "Hide BlueDiver")
        let heading = NSStackView(views: [statusIcon, spinner, statusTitle, NSView(), destination, model, end, close])
        heading.alignment = .centerY
        heading.spacing = 6
        heading.setCustomSpacing(10, after: destination)

        statusDetail.font = .systemFont(ofSize: 12)
        statusDetail.textColor = .secondaryLabelColor
        statusDetail.maximumNumberOfLines = 5
        statusDetail.lineBreakMode = .byWordWrapping
        statusDetail.cell?.truncatesLastVisibleLine = true
        statusDetail.preferredMaxLayoutWidth = Self.statusWidth
        statusDetail.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        approvalDetail.isEditable = false
        approvalDetail.drawsBackground = false
        approvalDetail.font = .systemFont(ofSize: 13)
        approvalDetail.textColor = .labelColor
        approvalDetail.textContainerInset = .zero
        approvalDetail.textContainer?.lineFragmentPadding = 0
        approvalDetail.textContainer?.widthTracksTextView = true
        approvalDetail.autoresizingMask = [.width]
        approvalDetail.isVerticallyResizable = true
        approvalDetail.setAccessibilityLabel("Actions awaiting approval")
        approvalScroll.drawsBackground = false
        approvalScroll.scrollerStyle = .legacy
        approvalScroll.autohidesScrollers = false
        approvalScroll.documentView = approvalDetail
        approvalHeight.isActive = true

        approvals.setViews([refuse, once, always], in: .trailing)
        approvals.spacing = 8
        let body = PanelStyle.column([heading, statusDetail, approvalScroll, approvals], spacing: 6)
        body.setCustomSpacing(10, after: approvalScroll)
        for row in body.arrangedSubviews {
            row.widthAnchor.constraint(equalTo: body.widthAnchor).isActive = true
        }
        return body
    }

    private static func icon(_ button: NSButton, _ symbol: String, size: CGFloat, label: String) {
        button.image = PanelStyle.symbol(symbol, size: size, weight: .semibold)
        button.imagePosition = .imageOnly
        button.isBordered = false
        button.contentTintColor = .secondaryLabelColor
        button.toolTip = label
        button.setAccessibilityLabel(label)
        button.widthAnchor.constraint(equalToConstant: 26).isActive = true
        button.heightAnchor.constraint(equalToConstant: 26).isActive = true
    }

    private func makeComposer() -> NSView {
        listen.setButtonType(.pushOnPushOff)
        Self.icon(listen, "mic", size: 13, label: "Listen for spoken instructions during the session")
        Self.icon(go, "arrow.up", size: 13, label: "Start")
        go.wantsLayer = true
        go.layer?.cornerRadius = 13

        let bar = NSBox()
        bar.boxType = .custom
        bar.titlePosition = .noTitle
        bar.cornerRadius = 14
        bar.borderWidth = 1
        bar.borderColor = .labelColor.withAlphaComponent(0.10)
        bar.fillColor = .labelColor.withAlphaComponent(0.05)
        bar.contentViewMargins = .zero

        let content = NSView()
        bar.contentView = content
        for view in [instruction, listen, go] {
            view.translatesAutoresizingMaskIntoConstraints = false
            content.addSubview(view)
        }
        NSLayoutConstraint.activate([
            instruction.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 13),
            instruction.trailingAnchor.constraint(equalTo: listen.leadingAnchor, constant: -8),
            instruction.topAnchor.constraint(equalTo: content.topAnchor, constant: 12),
            instruction.bottomAnchor.constraint(equalTo: content.bottomAnchor, constant: -12),
            listen.trailingAnchor.constraint(equalTo: go.leadingAnchor, constant: -4),
            listen.bottomAnchor.constraint(equalTo: go.bottomAnchor),
            go.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -8),
            go.bottomAnchor.constraint(equalTo: content.bottomAnchor, constant: -8),
        ])
        return bar
    }

    func setListening(_ on: Bool) {
        listen.state = on ? .on : .off
        listen.image = PanelStyle.symbol(on ? "mic.fill" : "mic.slash", size: 13, weight: .medium)
        listen.contentTintColor = on ? .controlAccentColor : .secondaryLabelColor
    }

    func show(_ phase: PanelPhase, detail: String, approval: String?, canRemember: Bool = false) {
        let style = phase.style
        statusIcon.image = PanelStyle.symbol(style.symbol, size: 13, weight: .semibold)
        statusIcon.contentTintColor = style.tint
        statusTitle.stringValue = style.title
        let busy = phase == .checking || phase == .connecting
        if busy == spinner.isHidden {
            spinner.isHidden = !busy
            statusIcon.isHidden = busy
            if busy { spinner.startAnimation(nil) } else { spinner.stopAnimation(nil) }
        }
        statusDetail.stringValue = detail
        statusDetail.toolTip = detail.isEmpty ? nil : detail
        statusDetail.isHidden = detail.isEmpty || approval != nil
        let newApproval = approvalScroll.isHidden || approvalDetail.string != approval
        approvalScroll.isHidden = approval == nil
        approvals.isHidden = approval == nil
        once.isHidden = !canRemember
        always.title = canRemember ? "Always Allow" : "Allow"
        always.toolTip = canRemember ? "Don’t ask again for this action in this app." : nil
        if let approval, newApproval {
            approvalScroll.hasVerticalScroller = false
            approvalDetail.setFrameSize(NSSize(width: Self.statusWidth, height: 24))
            approvalDetail.string = approval
            if let layout = approvalDetail.layoutManager, let container = approvalDetail.textContainer {
                layout.ensureLayout(for: container)
                let height = ceil(layout.usedRect(for: container).height) + 2
                approvalHeight.constant = min(108, max(24, height))
                approvalScroll.hasVerticalScroller = height > 108
            }
            approvalDetail.scrollRangeToVisible(NSRange(location: 0, length: 0))
        }
    }

    func updateAction(acting: Bool, connected: Bool) {
        let name = acting ? "Stop" : connected ? "Send" : "Start"
        go.image = PanelStyle.symbol(acting ? "stop.fill" : "arrow.up", size: acting ? 11 : 13, weight: .bold)
        go.contentTintColor = go.isEnabled ? .white : .tertiaryLabelColor
        let fill: NSColor = !go.isEnabled ? .quaternaryLabelColor : acting ? .systemRed : .controlAccentColor
        go.layer?.backgroundColor = fill.cgColor
        go.keyEquivalent = acting ? "" : "\r"
        go.keyEquivalentModifierMask = .command
        go.toolTip = acting ? "Stop the current task." : "\(name) (Return)"
        go.setAccessibilityLabel(name)
        composer.isHidden = !setup.isHidden && !acting && !connected
    }
}
