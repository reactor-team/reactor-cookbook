import AppKit
import ApplicationServices
import Carbon.HIToolbox
import BlueDiverKit
import ScreenCaptureKit

/// This Mac's main display, pointer and keyboard.
///
/// The screen is captured with ScreenCaptureKit, without this app's own
/// windows and without the applications in `hiddenApplications`, and nothing
/// is clicked or typed where one of those is. Input is posted as events tagged as BlueDiver's, so the user's own
/// are told apart from them. Control names and the keyboard's target are read
/// through the Accessibility API, which is the system's account and not the model's.
@MainActor
final class MacComputer: Computer {
    /// The longest side of the frames published, in pixels. The Python client's limit.
    static let maxSide = 1456
    /// Marks the events this app posts. "FREE" in ASCII.
    static let tag: Int64 = 0x4652_4545

    /// Applications that are never in the picture, by bundle identifier:
    /// password managers. More can be added to the `hidden` list in the app's
    /// defaults, such as `defaults write inc.reactor.bluediver hidden -array-add com.example.app`.
    static let hiddenByDefault = [
        "com.apple.Passwords", "com.apple.keychainaccess", "com.1password.1password", "com.agilebits.onepassword7",
        "com.bitwarden.desktop", "com.lastpass.LastPass", "com.dashlane.dashlanephonefinal", "org.keepassxc.keepassxc",
        "com.proton.pass.electron",
    ]

    static var hiddenApplications: Set<String> {
        Set(hiddenByDefault + (UserDefaults.standard.stringArray(forKey: "hidden") ?? []))
    }

    /// Called when the user presses Escape, anywhere.
    var onEscape: (() -> Void)?
    /// Called with the point of a click about to happen, so the app's own window can move from under it.
    var willClick: ((CGPoint) -> Void)?

    private let display = CGMainDisplayID()
    private let source = CGEventSource(stateID: .hidSystemState)
    private var stream: SCStream?
    private var output: FrameOutput?
    private var monitors: [Any] = []
    private var launches: NSObjectProtocol?
    private var userInput: UserInput?
    private(set) var lastUserInput = UserInput.other
    private var heldKeys: [CGKeyCode] = []
    private var heldButton: CGMouseButton?
    private var cut = false

    static var canSeeScreen: Bool { CGPreflightScreenCaptureAccess() }
    static var canControl: Bool { AXIsProcessTrusted() }

    // MARK: - Screen

    /// The main display without this app and the hidden applications that are running.
    static func shareableContent() async throws -> SCShareableContent {
        try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
    }

    private func picture() async throws -> SCContentFilter {
        let content = try await Self.shareableContent()
        guard let screen = content.displays.first(where: { $0.displayID == display }) else {
            throw ClientError(description: "The main display cannot be captured.")
        }
        let hidden = Self.hiddenApplications
        // Include known applications only. A new process must stay out until
        // its identity has been checked, even if refreshing the filter fails.
        let visible = content.applications.filter {
            $0.processID != ProcessInfo.processInfo.processIdentifier && !hidden.contains($0.bundleIdentifier)
        }
        guard !visible.isEmpty else { throw ClientError(description: "No applications can be shared.") }
        return SCContentFilter(display: screen, including: visible, exceptingWindows: [])
    }

    func start(clock: @escaping @Sendable () -> Int64, deliver: @escaping @Sendable (Frame) -> Void) async throws {
        let filter = try await picture()
        try Task.checkCancellation()
        let pixels = CGSize(
            width: filter.contentRect.width * CGFloat(filter.pointPixelScale),
            height: filter.contentRect.height * CGFloat(filter.pointPixelScale))
        let scale = min(1, CGFloat(Self.maxSide) / max(pixels.width, pixels.height))
        let configuration = SCStreamConfiguration()
        configuration.width = Int(pixels.width * scale) & ~1
        configuration.height = Int(pixels.height * scale) & ~1
        configuration.pixelFormat = kCVPixelFormatType_32BGRA
        configuration.minimumFrameInterval = CMTime(value: 1, timescale: 30)
        configuration.showsCursor = true

        let output = FrameOutput(clock: clock, deliver: deliver)
        let stream = SCStream(filter: filter, configuration: configuration, delegate: nil)
        try stream.addStreamOutput(output, type: .screen, sampleHandlerQueue: output.queue)
        try await stream.startCapture()
        output.keepAlive()
        self.stream = stream
        self.output = output
        watchTheUser()
        // A failed refresh leaves the previous list of allowed applications intact.
        launches = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didLaunchApplicationNotification, object: nil, queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                guard let self, let filter = try? await self.picture(), let stream = self.stream else { return }
                try? await stream.updateContentFilter(filter)
            }
        }
    }

    func stop() {
        output?.end()
        if let stream { Task { try? await stream.stopCapture() } }
        stream = nil
        output = nil
        monitors.forEach(NSEvent.removeMonitor)
        monitors = []
        if let launches { NSWorkspace.shared.notificationCenter.removeObserver(launches) }
        launches = nil
    }

    // MARK: - What is kept out of the picture

    /// The application whose window is on top at a point, leaving out this
    /// app's own windows, which clicks pass through or move away from.
    private func application(at point: CGPoint) -> NSRunningApplication? {
        let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[CFString: Any]]
        let own = ProcessInfo.processInfo.processIdentifier
        for window in windows ?? [] {
            guard let pid = window[kCGWindowOwnerPID] as? pid_t, pid != own,
                let frame = window[kCGWindowBounds] as? NSDictionary, let bounds = CGRect(dictionaryRepresentation: frame),
                bounds.contains(point), window[kCGWindowAlpha] as? Double ?? 1 > 0
            else { continue }
            // Windows come front to back: the first that holds the point is the one a click would reach.
            return NSRunningApplication(processIdentifier: pid)
        }
        return nil
    }

    /// The hidden application at a point, if one is on top there. The model
    /// cannot see it, so it must not click there.
    private func hiddenApplication(at point: CGPoint) -> String? {
        guard let app = application(at: point), let bundle = app.bundleIdentifier,
            Self.hiddenApplications.contains(bundle)
        else { return nil }
        return app.localizedName ?? bundle
    }

    private func refuseIfHidden(at point: CGPoint) throws {
        if let name = hiddenApplication(at: point) {
            throw ClientError(description: "\(name) is at that spot and is kept out of the picture, so nothing was done there.")
        }
    }

    private func refuseIfHiddenInFront() throws {
        if let app = NSWorkspace.shared.frontmostApplication, let bundle = app.bundleIdentifier,
            Self.hiddenApplications.contains(bundle)
        {
            throw ClientError(description: "\(app.localizedName ?? bundle) is in front and is kept out of the picture, so no key was pressed.")
        }
    }

    // MARK: - The user's own input

    private func watchTheUser() {
        guard monitors.isEmpty else { return }
        let seen: (NSEvent) -> Void = { [weak self] event in
            guard event.cgEvent?.getIntegerValueField(.eventSourceUserData) != Self.tag else { return }
            MainActor.assumeIsolated {
                switch event.type {
                case .keyDown: self?.userInput = .key
                case .scrollWheel: self?.userInput = .scroll
                default: self?.userInput = .click
                }
                if event.type == .keyDown, event.keyCode == kVK_Escape { self?.onEscape?() }
            }
        }
        let kinds: NSEvent.EventTypeMask = [.leftMouseDown, .rightMouseDown, .otherMouseDown, .scrollWheel, .keyDown]
        if let global = NSEvent.addGlobalMonitorForEvents(matching: kinds, handler: seen) { monitors.append(global) }
        // Escape in the app's own window stops too. Other input there is the
        // user answering a question, which is not taking over.
        let local = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard event.keyCode == kVK_Escape,
                event.cgEvent?.getIntegerValueField(.eventSourceUserData) != Self.tag
            else { return event }
            MainActor.assumeIsolated { self?.onEscape?() }
            return nil
        }
        if let local { monitors.append(local) }
    }

    func userActed() -> Bool {
        let input = userInput
        userInput = nil
        guard let input else { return false }
        lastUserInput = input
        return true
    }

    // MARK: - Acting

    func act(_ action: Action) async throws {
        cut = false
        switch action {
        case let .click(x, y, _, right, count):
            let at = point(x, y)
            try refuseIfHidden(at: at)
            willClick?(at)
            try await move(to: at)
            let button: CGMouseButton = right ? .right : .left
            for press in 1...max(1, count) {
                try mouse(right ? .rightMouseDown : .leftMouseDown, at, button, clicks: press)
                heldButton = button
                try await pause(20)
                try mouse(right ? .rightMouseUp : .leftMouseUp, at, button, clicks: press)
                heldButton = nil
                try await pause(40)
            }
        case let .move(x, y):
            try await move(to: point(x, y))
        case let .drag(x, y, x2, y2):
            let from = point(x, y), to = point(x2, y2)
            try refuseIfHidden(at: from)
            try refuseIfHidden(at: to)
            willClick?(from)
            try await move(to: from)
            try mouse(.leftMouseDown, from, .left)
            heldButton = .left
            try await pause(60)
            for step in 1...10 {
                let part = CGFloat(step) / 10
                try mouse(.leftMouseDragged, CGPoint(x: from.x + (to.x - from.x) * part, y: from.y + (to.y - from.y) * part), .left)
                try await pause(12)
            }
            try mouse(.leftMouseUp, to, .left)
            heldButton = nil
        case let .scroll(x, y, dx, dy):
            try refuseIfHidden(at: point(x, y))
            try await move(to: point(x, y))
            guard
                let event = CGEvent(
                    scrollWheelEvent2Source: source, units: .line, wheelCount: 2, wheel1: Int32(dy), wheel2: Int32(dx), wheel3: 0)
            else { throw ClientError(description: "the scroll could not be made") }
            post(event)
        case let .type(text):
            for piece in TypingPiece.pieces(of: text) {
                try checkKeyboardFocus()
                switch piece {
                case .enter: try press(CGKeyCode(kVK_Return), flags: [])
                case .tab: try press(CGKeyCode(kVK_Tab), flags: [])
                case let .text(units): try typeUnits(units)
                }
                try await pause(4)
            }
        case let .key(keys):
            try checkKeyboardFocus()
            defer { releaseKeys() }
            var flags: CGEventFlags = []
            var names = ConfirmRules.normalize(keys).split(separator: "+").map(String.init)
            guard let main = names.popLast(), let code = Self.keyCodes[main] else {
                throw ClientError(description: "there is no key called \(keys)")
            }
            for name in names {
                guard let modifier = Self.modifiers[name] else { throw ClientError(description: "there is no key called \(name)") }
                flags.insert(modifier.flag)
                try key(modifier.code, down: true, flags: flags)
                heldKeys.append(modifier.code)
            }
            try press(code, flags: flags)
        case .wait, .shown:
            break
        }
    }

    func release() {
        cut = true
        releaseKeys()
        if let button = heldButton, let at = CGEvent(source: nil)?.location {
            try? mouse(button == .right ? .rightMouseUp : .leftMouseUp, at, button)
            heldButton = nil
        }
    }

    private func releaseKeys() {
        while let code = heldKeys.popLast() { try? key(code, down: false, flags: []) }
    }

    /// A frame coordinate as a point on the display, in the units the pointer moves in.
    func point(_ x: Int, _ y: Int) -> CGPoint {
        let bounds = CGDisplayBounds(display)
        func along(_ value: Int, _ origin: CGFloat, _ size: CGFloat) -> CGFloat {
            origin + min(size - 1, max(0, (CGFloat(value) / 1000 * size).rounded()))
        }
        return CGPoint(x: along(x, bounds.minX, bounds.width), y: along(y, bounds.minY, bounds.height))
    }

    private func pause(_ milliseconds: Int) async throws {
        try await Task.sleep(for: .milliseconds(milliseconds))
        if cut { throw CancellationError() }
    }

    private func move(to point: CGPoint) async throws {
        try mouse(.mouseMoved, point, .left)
        try await pause(20)
    }

    private func mouse(_ type: CGEventType, _ point: CGPoint, _ button: CGMouseButton, clicks: Int = 1) throws {
        guard let event = CGEvent(mouseEventSource: source, mouseType: type, mouseCursorPosition: point, mouseButton: button)
        else { throw ClientError(description: "the pointer event could not be made") }
        event.setIntegerValueField(.mouseEventClickState, value: Int64(clicks))
        post(event)
    }

    private func key(_ code: CGKeyCode, down: Bool, flags: CGEventFlags) throws {
        guard let event = CGEvent(keyboardEventSource: source, virtualKey: code, keyDown: down) else {
            throw ClientError(description: "the key event could not be made")
        }
        event.flags = flags
        post(event)
    }

    private func press(_ code: CGKeyCode, flags: CGEventFlags) throws {
        try key(code, down: true, flags: flags)
        try key(code, down: false, flags: flags)
    }

    /// Type a few characters as themselves, whatever the keyboard layout.
    private func typeUnits(_ units: [UInt16]) throws {
        for down in [true, false] {
            guard let event = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: down) else {
                throw ClientError(description: "the key event could not be made")
            }
            event.flags = []
            event.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
            post(event)
        }
    }

    private func post(_ event: CGEvent) {
        event.setIntegerValueField(.eventSourceUserData, value: Self.tag)
        event.post(tap: .cghidEventTap)
    }

    private static let modifiers: [String: (code: CGKeyCode, flag: CGEventFlags)] = [
        "cmd": (CGKeyCode(kVK_Command), .maskCommand), "shift": (CGKeyCode(kVK_Shift), .maskShift),
        "alt": (CGKeyCode(kVK_Option), .maskAlternate), "ctrl": (CGKeyCode(kVK_Control), .maskControl),
    ]

    /// Keys by name, at their places on a US keyboard. `delete` is the key a
    /// Mac keyboard calls delete, which removes the character before the cursor.
    private static let keyCodes: [String: CGKeyCode] = {
        var codes: [String: Int] = [
            "return": kVK_Return, "escape": kVK_Escape, "esc": kVK_Escape, "tab": kVK_Tab, "space": kVK_Space,
            "delete": kVK_Delete, "backspace": kVK_Delete, "forwarddelete": kVK_ForwardDelete,
            "up": kVK_UpArrow, "down": kVK_DownArrow, "left": kVK_LeftArrow, "right": kVK_RightArrow,
            "home": kVK_Home, "end": kVK_End, "pageup": kVK_PageUp, "pagedown": kVK_PageDown,
            "f1": kVK_F1, "f2": kVK_F2, "f3": kVK_F3, "f4": kVK_F4, "f5": kVK_F5, "f6": kVK_F6,
            "f7": kVK_F7, "f8": kVK_F8, "f9": kVK_F9, "f10": kVK_F10, "f11": kVK_F11, "f12": kVK_F12,
            "a": kVK_ANSI_A, "b": kVK_ANSI_B, "c": kVK_ANSI_C, "d": kVK_ANSI_D, "e": kVK_ANSI_E, "f": kVK_ANSI_F,
            "g": kVK_ANSI_G, "h": kVK_ANSI_H, "i": kVK_ANSI_I, "j": kVK_ANSI_J, "k": kVK_ANSI_K, "l": kVK_ANSI_L,
            "m": kVK_ANSI_M, "n": kVK_ANSI_N, "o": kVK_ANSI_O, "p": kVK_ANSI_P, "q": kVK_ANSI_Q, "r": kVK_ANSI_R,
            "s": kVK_ANSI_S, "t": kVK_ANSI_T, "u": kVK_ANSI_U, "v": kVK_ANSI_V, "w": kVK_ANSI_W, "x": kVK_ANSI_X,
            "y": kVK_ANSI_Y, "z": kVK_ANSI_Z,
            "0": kVK_ANSI_0, "1": kVK_ANSI_1, "2": kVK_ANSI_2, "3": kVK_ANSI_3, "4": kVK_ANSI_4, "5": kVK_ANSI_5,
            "6": kVK_ANSI_6, "7": kVK_ANSI_7, "8": kVK_ANSI_8, "9": kVK_ANSI_9,
            "-": kVK_ANSI_Minus, "=": kVK_ANSI_Equal, "[": kVK_ANSI_LeftBracket, "]": kVK_ANSI_RightBracket,
            ";": kVK_ANSI_Semicolon, "'": kVK_ANSI_Quote, ",": kVK_ANSI_Comma, ".": kVK_ANSI_Period,
            "/": kVK_ANSI_Slash, "\\": kVK_ANSI_Backslash, "`": kVK_ANSI_Grave,
        ]
        codes.merge(modifiers.mapValues { Int($0.code) }) { own, _ in own }
        return codes.mapValues { CGKeyCode($0) }
    }()

    // MARK: - What the system says is there

    func context() -> [String: String] {
        guard let app = NSWorkspace.shared.frontmostApplication,
            !Self.hiddenApplications.contains(app.bundleIdentifier ?? "")
        else { return [:] }
        var context = ["app": app.localizedName ?? ""]
        if Self.canControl {
            let element = AXUIElementCreateApplication(app.processIdentifier)
            AXUIElementSetMessagingTimeout(element, 0.1)
            if let window = Self.element(element, kAXFocusedWindowAttribute), let title = Self.text(window, kAXTitleAttribute) {
                context["window"] = title
            }
        }
        return context
    }

    func controlName(x: Int, y: Int) -> String? {
        guard Self.canControl else { return nil }
        let at = point(x, y)
        // Asked of the application under the point, not of the whole system:
        // the system would answer with this app's overlay, which is on top of everything.
        guard let owner = application(at: at) else { return nil }
        let app = AXUIElementCreateApplication(owner.processIdentifier)
        AXUIElementSetMessagingTimeout(app, 0.15)
        var found: AXUIElement?
        guard AXUIElementCopyElementAtPosition(app, Float(at.x), Float(at.y), &found) == .success, let leaf = found else {
            return nil
        }
        let pressed: Set<String> = [
            kAXButtonRole, kAXMenuItemRole, kAXMenuBarItemRole, kAXMenuButtonRole, kAXPopUpButtonRole, kAXCheckBoxRole,
            kAXRadioButtonRole, "AXLink",
        ]
        var node = leaf
        for _ in 0..<5 {
            guard let role = Self.text(node, kAXRoleAttribute) else { break }
            if pressed.contains(role) {
                let names = [kAXTitleAttribute, kAXDescriptionAttribute, kAXValueAttribute].compactMap { Self.text(node, $0) }
                return names.isEmpty ? nil : names.joined(separator: " / ")
            }
            guard role != kAXWindowRole, role != kAXApplicationRole, let parent = Self.element(node, kAXParentAttribute) else {
                break
            }
            node = parent
        }
        // A control drawn by a web page or a custom view often says only what
        // its text is. A long text is a paragraph, not a control.
        let words = Self.text(leaf, kAXTitleAttribute) ?? Self.text(leaf, kAXDescriptionAttribute) ?? Self.text(leaf, kAXValueAttribute)
        return words.flatMap { $0.count <= 40 ? $0 : nil }
    }

    private struct KeyboardFocus: Equatable {
        let owner: pid_t?
        let element: AXUIElement?
        let target: TypingTarget
    }

    private var checkedFocus: KeyboardFocus?

    private func keyboardFocus() -> KeyboardFocus {
        let owner = NSWorkspace.shared.frontmostApplication?.processIdentifier
        let element = focusedElement()
        return KeyboardFocus(owner: owner, element: element, target: typingTarget(element))
    }

    func keyboardDestinationCheck() -> () -> Bool {
        let original = keyboardFocus()
        return { self.keyboardFocus() == original }
    }

    func typingTarget() -> TypingTarget {
        // Keep the identity from before any question about typing into an unknown field.
        let focus = keyboardFocus()
        checkedFocus = focus
        return focus.target
    }

    private func checkKeyboardFocus() throws {
        try refuseIfHiddenInFront()
        let focus = keyboardFocus()
        guard focus.owner != nil, focus == checkedFocus, focus.target != .secure, !userActed() else {
            throw ClientError(description: "Keyboard input stopped because the target changed or you took control.")
        }
    }

    private func focusedElement() -> AXUIElement? {
        guard Self.canControl else { return nil }
        let system = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(system, 0.15)
        return Self.element(system, kAXFocusedUIElementAttribute)
    }

    private func typingTarget(_ focused: AXUIElement?) -> TypingTarget {
        if IsSecureEventInputEnabled() { return .secure }
        guard let focused else { return .unknown }
        var owner: pid_t = 0
        if AXUIElementGetPid(focused, &owner) == .success, owner == ProcessInfo.processInfo.processIdentifier {
            return .other("BlueDiver's own window")
        }
        guard let role = Self.text(focused, kAXRoleAttribute) else { return .unknown }
        if Self.text(focused, kAXSubroleAttribute) == kAXSecureTextFieldSubrole { return .secure }
        if [kAXTextFieldRole, kAXTextAreaRole, kAXComboBoxRole].contains(role) { return .text }
        var settable = DarwinBoolean(false)
        if AXUIElementIsAttributeSettable(focused, kAXSelectedTextAttribute as CFString, &settable) == .success, settable.boolValue {
            return .text
        }
        // A web page that has not said which of its fields has the keyboard.
        if role == "AXWebArea" { return .unknown }
        return .other(Self.text(focused, kAXRoleDescriptionAttribute) ?? role)
    }

    private static func value(_ element: AXUIElement, _ attribute: String) -> CFTypeRef? {
        var value: CFTypeRef?
        return AXUIElementCopyAttributeValue(element, attribute as CFString, &value) == .success ? value : nil
    }

    private static func text(_ element: AXUIElement, _ attribute: String) -> String? {
        (value(element, attribute) as? String).flatMap { $0.isEmpty ? nil : $0 }
    }

    private static func element(_ element: AXUIElement, _ attribute: String) -> AXUIElement? {
        guard let value = value(element, attribute), CFGetTypeID(value) == AXUIElementGetTypeID() else { return nil }
        return (value as! AXUIElement)
    }
}

/// Turns the capture stream's buffers into stamped frames.
///
/// Each frame is stamped with when the system captured it, moved onto the
/// session's clock. A screen that has not changed is delivered again with the
/// new time, about ten times a second, because the model waits for a frame
/// captured after its last actions ran.
private final class FrameOutput: NSObject, SCStreamOutput, @unchecked Sendable {
    let queue = DispatchQueue(label: "inc.reactor.bluediver.screen")
    private let clock: @Sendable () -> Int64
    private let deliver: @Sendable (Frame) -> Void
    // Touched on `queue` only.
    private var last: (pixels: Data, width: Int, height: Int)?
    private var deliveredAt = DispatchTime.now()
    private var timer: DispatchSourceTimer?

    init(clock: @escaping @Sendable () -> Int64, deliver: @escaping @Sendable (Frame) -> Void) {
        self.clock = clock
        self.deliver = deliver
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer buffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen, buffer.isValid else { return }
        let attachments = CMSampleBufferGetSampleAttachmentsArray(buffer, createIfNecessary: false) as? [[SCStreamFrameInfo: Any]]
        let status = (attachments?.first?[.status] as? Int).flatMap(SCFrameStatus.init(rawValue:))
        let age = CMTimeGetSeconds(CMTimeSubtract(CMClockGetTime(CMClockGetHostTimeClock()), buffer.presentationTimeStamp))
        let capturedAt = clock() - Int64(max(0, age) * 1_000_000)
        switch status {
        case .complete:
            guard let image = buffer.imageBuffer else { return }
            last = Self.copy(image)
            send(capturedAt)
        case .idle:
            // Nothing changed up to this moment. Often enough to be useful, no more.
            if deliveredAt + .milliseconds(100) <= .now() { send(capturedAt) }
        default:
            break
        }
    }

    /// If the stream goes quiet on a still screen, keep saying so. A change
    /// captured a tenth of a second ago would have been delivered by now, so
    /// the last picture is stamped as that old.
    func keepAlive() {
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + .milliseconds(100), repeating: .milliseconds(100))
        timer.setEventHandler { [weak self] in
            guard let self, self.deliveredAt + .milliseconds(150) <= .now() else { return }
            self.send(self.clock() - 100_000)
        }
        timer.resume()
        queue.async { self.timer = timer }
    }

    func end() {
        queue.async {
            self.timer?.cancel()
            self.timer = nil
            self.last = nil
        }
    }

    private func send(_ capturedAt: Int64) {
        guard let last else { return }
        deliveredAt = .now()
        deliver(Frame(pixels: last.pixels, width: last.width, height: last.height, capturedAtUs: capturedAt))
    }

    private static func copy(_ image: CVPixelBuffer) -> (pixels: Data, width: Int, height: Int)? {
        CVPixelBufferLockBaseAddress(image, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(image) else { return nil }
        let width = CVPixelBufferGetWidth(image), height = CVPixelBufferGetHeight(image)
        let stride = CVPixelBufferGetBytesPerRow(image)
        var pixels = Data(count: width * height * 4)
        pixels.withUnsafeMutableBytes { target in
            for row in 0..<height {
                target.baseAddress!.advanced(by: row * width * 4).copyMemory(from: base.advanced(by: row * stride), byteCount: width * 4)
            }
        }
        return (pixels, width, height)
    }
}
