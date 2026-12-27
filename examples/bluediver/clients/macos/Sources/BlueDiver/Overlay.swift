import AppKit

/// What BlueDiver draws over the screen while a session is open: a ring where
/// it acts, and a line of text saying what it is doing or has heard.
///
/// Clicks pass through it, and it is never in the picture the model is sent.
@MainActor
final class Overlay {
    private let window: NSWindow
    private let caption = NSTextField(labelWithString: "")
    private let pill = NSVisualEffectView()
    private let screenFrame: NSRect

    init() {
        screenFrame = NSScreen.screens.first?.frame ?? .zero
        window = NSWindow(contentRect: screenFrame, styleMask: .borderless, backing: .buffered, defer: false)
        window.isOpaque = false
        window.backgroundColor = .clear
        window.hasShadow = false
        window.ignoresMouseEvents = true
        window.level = .statusBar
        window.isReleasedWhenClosed = false
        window.collectionBehavior = [.canJoinAllSpaces, .stationary, .fullScreenAuxiliary]

        let content = NSView(frame: NSRect(origin: .zero, size: screenFrame.size))
        content.wantsLayer = true
        window.contentView = content

        pill.appearance = NSAppearance(named: .darkAqua)
        pill.material = .hudWindow
        pill.blendingMode = .behindWindow
        pill.state = .active
        pill.wantsLayer = true
        pill.layer?.cornerRadius = 18
        pill.layer?.masksToBounds = true
        pill.layer?.borderWidth = 1
        pill.layer?.borderColor = NSColor.white.withAlphaComponent(0.14).cgColor
        pill.translatesAutoresizingMaskIntoConstraints = false
        pill.isHidden = true

        let icon = NSImageView()
        icon.image = PanelStyle.symbol("cursorarrow", size: 13, weight: .medium)
        icon.contentTintColor = .secondaryLabelColor
        icon.widthAnchor.constraint(equalToConstant: 17).isActive = true
        caption.textColor = .white
        caption.font = .systemFont(ofSize: 14, weight: .medium)
        caption.lineBreakMode = .byTruncatingTail
        caption.maximumNumberOfLines = 2
        let width = min(620, max(240, screenFrame.width - 48))
        caption.preferredMaxLayoutWidth = width - 59
        caption.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        let contents = NSStackView(views: [icon, caption])
        contents.alignment = .top
        contents.spacing = 10
        contents.translatesAutoresizingMaskIntoConstraints = false
        pill.addSubview(contents)
        content.addSubview(pill)
        NSLayoutConstraint.activate([
            contents.leadingAnchor.constraint(equalTo: pill.leadingAnchor, constant: 16),
            contents.trailingAnchor.constraint(equalTo: pill.trailingAnchor, constant: -16),
            contents.topAnchor.constraint(equalTo: pill.topAnchor, constant: 10),
            contents.bottomAnchor.constraint(equalTo: pill.bottomAnchor, constant: -10),
            pill.centerXAnchor.constraint(equalTo: content.centerXAnchor),
            pill.bottomAnchor.constraint(equalTo: content.bottomAnchor, constant: -96),
            pill.widthAnchor.constraint(lessThanOrEqualToConstant: width),
        ])
    }

    func show() { window.orderFrontRegardless() }

    func hide() {
        say(nil)
        window.orderOut(nil)
    }

    /// Show one line of text, or none.
    func say(_ text: String?) {
        caption.stringValue = text ?? ""
        pill.isHidden = (text ?? "").isEmpty
    }

    /// Draw a ring that fades, at a point in screen coordinates with the origin at the top left.
    func mark(_ point: CGPoint) {
        guard let layer = window.contentView?.layer else { return }
        let ring = CALayer()
        let radius: CGFloat = 15
        let path = CGPath(ellipseIn: CGRect(x: -radius, y: -radius, width: radius * 2, height: radius * 2), transform: nil)
        let outline = CAShapeLayer()
        outline.path = path
        outline.fillColor = NSColor.clear.cgColor
        outline.strokeColor = NSColor.black.withAlphaComponent(0.7).cgColor
        outline.lineWidth = 5
        let stroke = CAShapeLayer()
        stroke.path = path
        stroke.fillColor = NSColor.clear.cgColor
        stroke.strokeColor = NSColor.controlAccentColor.cgColor
        stroke.lineWidth = 2.5
        ring.addSublayer(outline)
        ring.addSublayer(stroke)
        ring.position = CGPoint(x: point.x - screenFrame.minX, y: screenFrame.height - point.y)
        ring.opacity = 0
        layer.addSublayer(ring)

        let fade = CABasicAnimation(keyPath: "opacity")
        fade.fromValue = 1
        fade.toValue = 0
        let both = CAAnimationGroup()
        both.animations = [fade]
        if !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion {
            let grow = CABasicAnimation(keyPath: "transform.scale")
            grow.fromValue = 0.75
            grow.toValue = 1.5
            both.animations?.append(grow)
        }
        both.duration = 0.6
        CATransaction.begin()
        CATransaction.setCompletionBlock { ring.removeFromSuperlayer() }
        ring.add(both, forKey: nil)
        CATransaction.commit()
    }
}
