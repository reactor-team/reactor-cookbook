import AppKit

/// The two permissions the app needs, in the order the guide asks for them.
/// Screen recording comes last: the app has to reopen after it is allowed.
enum Permission: CaseIterable {
    case control, screen

    /// The name of the list in System Settings.
    @MainActor var title: String {
        switch self {
        case .screen: return "Screen & System Audio Recording"
        case .control:
            let version = ProcessInfo.processInfo.operatingSystemVersion
            return version.majorVersion == 27 && version.minorVersion < 3 ? "Device Control and Data Access" : "Accessibility"
        }
    }

    /// The name `tccutil` and the System Settings link use.
    var service: String { self == .screen ? "ScreenCapture" : "Accessibility" }

    /// What macOS allows this app now, as a new process sees it. The answer
    /// about the screen does not change within a process that is running.
    static func allowed() async -> Set<Permission> {
        guard let program = Bundle.main.executableURL else { return [] }
        return await Task.detached {
            let output = run(program, ["--permissions"]) ?? ""
            return Set(allCases.filter { output.contains($0.service) })
        }.value
    }

    /// Clear this app's own entry. macOS ties an entry to one build of the app,
    /// and an entry from an older build looks turned on but allows nothing.
    func forget() async {
        guard let bundle = Bundle.main.bundleIdentifier else { return }
        let service = self.service
        await Task.detached { _ = Self.run(URL(fileURLWithPath: "/usr/bin/tccutil"), ["reset", service, bundle]) }.value
    }

    private static func run(_ program: URL, _ arguments: [String]) -> String? {
        let process = Process()
        let pipe = Pipe()
        process.executableURL = program
        process.arguments = arguments
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        guard (try? process.run()) != nil else { return nil }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        return String(decoding: data, as: UTF8.self)
    }
}

/// A card that sits by the System Settings window and holds the app's icon,
/// ready to drag into the list. It follows the window, moves on to the next
/// permission by itself, and goes away when both are allowed.
@MainActor
final class PermissionGuide {
    private static let settings = "com.apple.systempreferences"
    private static let size = NSSize(width: 440, height: 108)

    /// Called when a new process would have both permissions.
    var onAllowed: (() -> Void)?
    var isActive: Bool { current != nil }
    /// True from picking up the icon until it is dropped. Asking macOS for a
    /// permission lists the app again, switched off, so nothing asks meanwhile.
    private(set) var dragging = false

    private let panel: NSPanel
    private let title = PanelStyle.label("", size: 14, weight: .semibold)
    private let detail = PanelStyle.label("", size: 12, color: .secondaryLabelColor)
    private let arrow = NSImageView()
    private var current: Permission?
    private var follow: Timer?
    private var check: Task<Void, Never>?
    private var opened = Date.distantPast

    init() {
        panel = NSPanel(contentRect: NSRect(origin: .zero, size: Self.size),
                        styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        panel.level = .floating
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.hidesOnDeactivate = false
        panel.isReleasedWhenClosed = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.contentView = makeCard()
    }

    /// Open the list for one permission and show the card beside it.
    func start(_ permission: Permission) {
        current = permission
        title.stringValue = "Drag BlueDiver into the list"
        detail.stringValue = permission == .screen
            ? "Use the top list. Then check that its switch is on."
            : "Then check that its switch is on."
        panel.setAccessibilityLabel("Allow \(permission.title)")
        check?.cancel()
        check = Task { [weak self] in
            self?.openSettings(permission)
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                if self?.dragging == true { continue }
                let allowed = await Permission.allowed()
                guard !Task.isCancelled, let self else { return }
                if self.advance(allowed) { return }
            }
        }
    }

    /// Replace an entry from an older build only when the user is adding this
    /// one. Doing it at any other time could take away a permission just given.
    private func dragChanged(_ started: Bool) {
        dragging = started
        guard started, let current else { return }
        Task { await current.forget() }
    }

    func stop() {
        check?.cancel()
        follow?.invalidate()
        follow = nil
        current = nil
        panel.orderOut(nil)
    }

    /// Move to the next missing permission. True when this one is finished with.
    private func advance(_ allowed: Set<Permission>) -> Bool {
        guard let current, allowed.contains(current) else { return false }
        if let next = Permission.allCases.first(where: { !allowed.contains($0) }) {
            start(next)
        } else {
            stop()
            onAllowed?()
        }
        return true
    }

    private func openSettings(_ permission: Permission) {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_" + permission.service) {
            NSWorkspace.shared.open(url)
        }
        opened = Date()
        guard follow == nil else { return }
        follow = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.place() }
        }
    }

    /// Keep the card by the window, and out of the way when another app is in front.
    private func place() {
        let app = NSRunningApplication.runningApplications(withBundleIdentifier: Self.settings).first
        let waiting = Date().timeIntervalSince(opened) < 5
        guard let app else {
            if !waiting { stop() }
            return
        }
        guard app.isActive, let window = Self.window(of: app.processIdentifier) else {
            panel.orderOut(nil)
            return
        }
        panel.setFrameOrigin(Self.origin(beside: window, on: NSScreen.screens.map(\.visibleFrame)))
        if !panel.isVisible {
            panel.orderFrontRegardless()
            animate()
        }
    }

    /// Under the window where there is room, otherwise over its lower edge.
    static func origin(beside window: NSRect, on screens: [NSRect]) -> NSPoint {
        let middle = NSPoint(x: window.midX, y: window.midY)
        let screen = screens.first { $0.contains(middle) } ?? screens.first ?? window
        let below = window.minY - size.height - 10
        let x = min(max(window.midX - size.width / 2, screen.minX + 8), screen.maxX - size.width - 8)
        return NSPoint(x: x, y: below >= screen.minY ? below : max(window.minY, screen.minY) + 14)
    }

    /// The largest ordinary window of a process, with the origin at the bottom left.
    private static func window(of process: pid_t) -> NSRect? {
        let options: CGWindowListOption = [.optionOnScreenOnly, .excludeDesktopElements]
        let windows = CGWindowListCopyWindowInfo(options, kCGNullWindowID) as? [[String: Any]] ?? []
        let frames = windows.compactMap { info -> CGRect? in
            guard info[kCGWindowOwnerPID as String] as? pid_t == process,
                  info[kCGWindowLayer as String] as? Int == 0,
                  let bounds = info[kCGWindowBounds as String] as? NSDictionary else { return nil }
            return CGRect(dictionaryRepresentation: bounds)
        }
        guard let frame = frames.max(by: { $0.width * $0.height < $1.width * $1.height }), frame.height > 200,
              let top = NSScreen.screens.first?.frame.maxY else { return nil }
        return NSRect(x: frame.minX, y: top - frame.maxY, width: frame.width, height: frame.height)
    }

    private func animate() {
        guard !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion else { return }
        let move = CABasicAnimation(keyPath: "transform.translation.y")
        move.fromValue = -3
        move.toValue = 5
        move.duration = 0.6
        move.autoreverses = true
        move.repeatCount = .infinity
        move.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        arrow.layer?.add(move, forKey: "point")
    }

    private func makeCard() -> NSView {
        let card = NSVisualEffectView(frame: NSRect(origin: .zero, size: Self.size))
        card.material = .popover
        card.state = .active
        card.wantsLayer = true
        card.layer?.cornerRadius = 18
        card.layer?.masksToBounds = true
        card.layer?.borderWidth = 1
        card.layer?.borderColor = NSColor.systemBlue.withAlphaComponent(0.45).cgColor

        arrow.image = PanelStyle.symbol("arrow.up", size: 20, weight: .bold)
        arrow.contentTintColor = .systemBlue
        arrow.wantsLayer = true
        arrow.setAccessibilityElement(false)
        detail.maximumNumberOfLines = 2
        detail.lineBreakMode = .byWordWrapping
        detail.preferredMaxLayoutWidth = 250
        let close = NSButton(image: PanelStyle.symbol("xmark", size: 10, weight: .semibold) ?? NSImage(),
                             target: self, action: #selector(closePressed))
        close.isBordered = false
        close.contentTintColor = .secondaryLabelColor
        close.setAccessibilityLabel("Close")

        let icon = AppDragView(url: Bundle.main.bundleURL)
        icon.onDrag = { [weak self] in self?.dragChanged($0) }
        let row = NSStackView(views: [
            icon, PanelStyle.column([title, detail], spacing: 4), NSView(), arrow,
        ])
        row.spacing = 14
        row.alignment = .centerY
        for view in [row, close] {
            view.translatesAutoresizingMaskIntoConstraints = false
            card.addSubview(view)
        }
        NSLayoutConstraint.activate([
            row.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 18),
            row.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -34),
            row.centerYAnchor.constraint(equalTo: card.centerYAnchor),
            close.topAnchor.constraint(equalTo: card.topAnchor, constant: 10),
            close.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -12),
        ])
        return card
    }

    @objc private func closePressed() { stop() }
}

/// The app's icon, dragged as a file URL just as Finder does. A drag never moves
/// the app, and its result does not imply that macOS granted access.
@MainActor
final class AppDragView: NSView, NSDraggingSource {
    private static let side: CGFloat = 72
    /// Called with true when a drag starts and false when it ends.
    var onDrag: ((Bool) -> Void)?
    private let url: URL
    private let image = NSImageView(image: NSApp.applicationIconImage)

    init(url: URL) {
        self.url = url
        super.init(frame: .zero)
        image.imageScaling = .scaleProportionallyUpOrDown
        image.translatesAutoresizingMaskIntoConstraints = false
        addSubview(image)
        NSLayoutConstraint.activate([
            widthAnchor.constraint(equalToConstant: Self.side),
            heightAnchor.constraint(equalToConstant: Self.side),
            image.leadingAnchor.constraint(equalTo: leadingAnchor),
            image.trailingAnchor.constraint(equalTo: trailingAnchor),
            image.topAnchor.constraint(equalTo: topAnchor),
            image.bottomAnchor.constraint(equalTo: bottomAnchor),
        ])
        setAccessibilityElement(true)
        setAccessibilityRole(.image)
        setAccessibilityLabel("BlueDiver.app. Drag it to the permissions list in System Settings")
    }

    required init?(coder: NSCoder) { fatalError("Use init(url:)") }

    override var mouseDownCanMoveWindow: Bool { false }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override func hitTest(_ point: NSPoint) -> NSView? { super.hitTest(point) == nil ? nil : self }
    override func resetCursorRects() { addCursorRect(bounds, cursor: .openHand) }

    override func mouseDown(with event: NSEvent) {
        // Keep the drag gesture in this view even when the panel is inactive.
    }

    func makeDragItem() -> NSDraggingItem { NSDraggingItem(pasteboardWriter: url as NSURL) }

    override func mouseDragged(with event: NSEvent) {
        let item = makeDragItem()
        item.setDraggingFrame(bounds, contents: image.image)
        beginDraggingSession(with: [item], event: event, source: self)
        image.alphaValue = 0.35
        onDrag?(true)
    }

    func draggingSession(_ session: NSDraggingSession, sourceOperationMaskFor context: NSDraggingContext) -> NSDragOperation {
        context == .outsideApplication ? .copy : []
    }

    func draggingSession(_ session: NSDraggingSession, endedAt point: NSPoint, operation: NSDragOperation) {
        image.alphaValue = 1
        onDrag?(false)
    }
}
