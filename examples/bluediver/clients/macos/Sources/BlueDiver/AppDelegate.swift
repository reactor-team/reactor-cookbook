import AVFoundation
import AppKit
import BlueDiverKit
import os

/// The app: a menu-bar item, one small floating panel, and the overlay.
///
/// The panel takes instructions, says what is happening, asks before a chunk
/// that needs a yes, and stops. A session opens with the first instruction, or
/// when you ask it to listen, and stays open so the next one can be typed or
/// spoken. It ends when you end it, or after `idleLimit` with no task: the
/// screen leaves this Mac only while a session is open, and a hosted GPU is
/// held no longer.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    static let idleLimit = Duration.seconds(300)

    private let local: Bool
    private let models: [ModelChoice]
    private var configuration: Result<ConnectionSetup, Error>
    private var opening: Task<Void, Never>?
    private var item: NSStatusItem?
    private var panel: NSPanel!
    private var view: PanelView!
    private var showingPause = false
    private var notice: (phase: PanelPhase, detail: String)?
    private var approval: String?
    private lazy var setup = PermissionSetup(target: self, check: #selector(checkAgain))
    private var permissionCheck: Timer?
    private enum ScreenCheck { case pending, checking, allowed, failed }
    private var screenCheck = ScreenCheck.pending
    private let overlay = Overlay()

    private var session: ReactorSession?
    private var client: BlueDiverClient?
    private var computer: MacComputer?
    private var connecting = false
    private var idle: Task<Void, Never>?

    /// The instruction given with `--task`, until it is sent. Such a run also
    /// writes what the panel says to the system log.
    private var firstTask: String?
    private let log: Logger?

    init(local: Bool, task: String? = nil) {
        self.local = local
        firstTask = task
        log = task == nil ? nil : Logger(subsystem: "inc.reactor.bluediver", category: "task")
        models = local ? [] : (try? ModelChoice.all(ProcessInfo.processInfo.environment)) ?? []
        let last = UserDefaults.standard.string(forKey: "model")
        let choice = models.first { $0.name == last }
        configuration = Result { try ConnectionSetup(local: local, choice: choice) }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        buildPanel()
        setup.guide.onAllowed = { [weak self] in self?.reopen() }
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        item.button?.title = "BlueDiver"
        if let url = Bundle.main.url(forResource: "BlueDiverMenu", withExtension: "svg"),
           let logo = NSImage(contentsOf: url) {
            item.button?.image = MenuBarLogo.image(logo, beside: item.button?.font ?? .menuBarFont(ofSize: 0))
            item.button?.imagePosition = .imageLeading
            item.button?.imageHugsTitle = true
        }
        let menu = NSMenu()
        menu.addItem(withTitle: "Show BlueDiver", action: #selector(showPanel), keyEquivalent: "").target = self
        menu.addItem(withTitle: "Stop the Task", action: #selector(stopTask), keyEquivalent: "").target = self
        menu.addItem(withTitle: "End the Session", action: #selector(endSession), keyEquivalent: "").target = self
        menu.addItem(.separator())
        menu.addItem(withTitle: "Forget Allowed Actions", action: #selector(forgetAllowed), keyEquivalent: "").target = self
        menu.addItem(withTitle: "Quit BlueDiver", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        item.menu = menu
        self.item = item
        showPanel()
        if !MacComputer.canControl {
            setup.guide.start(.control)
        } else if !MacComputer.canSeeScreen {
            setup.guide.start(.screen)
        }
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if connecting, let opening {
            opening.cancel()
            Task {
                await opening.value
                sender.reply(toApplicationShouldTerminate: true)
            }
            return .terminateLater
        }
        guard session != nil else { return .terminateNow }
        // End the session before leaving: a hosted one holds a GPU until it is ended.
        Task {
            await close(saying: nil)
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }

    // MARK: - The panel

    private func buildPanel() {
        panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: PanelView.width, height: 1),
            styleMask: [.titled, .closable, .fullSizeContentView, .nonactivatingPanel], backing: .buffered, defer: false)
        panel.title = "BlueDiver"
        panel.titleVisibility = .hidden
        panel.titlebarAppearsTransparent = true
        panel.isMovableByWindowBackground = true
        for button in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
            panel.standardWindowButton(button)?.isHidden = true
        }
        panel.level = .floating
        panel.hidesOnDeactivate = false
        panel.isReleasedWhenClosed = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        // The capture filter keeps this window from the model. It stays visible to
        // other captures, so the panel works over Screen Sharing.

        let target = try? configuration.get()
        view = PanelView(destination: target?.destination, models: models, setup: setup)
        if let chosen = models.firstIndex(where: { $0.deployment == target?.model }) { view.model.selectItem(at: chosen) }
        view.model.target = self
        view.model.action = #selector(modelChosen)
        view.model.toolTip = target?.destination
        view.instruction.onSubmit = { [weak self] in self?.enter() }
        view.instruction.onEdit = { [weak self] in self?.resizePanel() }
        view.close.target = panel
        view.close.action = #selector(NSWindow.orderOut(_:))
        view.go.target = self
        view.go.action = #selector(goPressed)
        view.always.target = self
        view.always.action = #selector(answerAlways)
        view.once.target = self
        view.once.action = #selector(answerYes)
        view.refuse.target = self
        view.refuse.action = #selector(answerNo)
        view.listen.target = self
        view.listen.action = #selector(listenToggled)
        view.setListening(UserDefaults.standard.bool(forKey: "listen") && MacMicrophone.allowed)
        view.end.target = self
        view.end.action = #selector(endSession)
        panel.contentView = view
        refresh()
        if let visible = NSScreen.main?.visibleFrame {
            panel.setFrameTopLeftPoint(NSPoint(x: visible.maxX - PanelView.width - 20, y: visible.maxY - 20))
        }
    }

    @objc private func showPanel() {
        panel.orderFrontRegardless()
        refresh()
    }

    private var acting: Bool { client?.isActing ?? false }

    /// Start again with the same settings. macOS lets a process record the
    /// screen only if that was allowed when the process started.
    private func reopen() {
        guard !MacComputer.canSeeScreen else { return refresh() }
        Relaunch.open(arguments: Array(CommandLine.arguments.dropFirst())) { opened in
            if opened { Task { @MainActor in NSApp.terminate(nil) } }
        }
    }

    /// macOS can offer to reopen the app after a permission changes, and starts
    /// it without the key. Leave a helper behind to start it properly.
    func applicationWillTerminate(_ notification: Notification) {
        guard setup.guide.isActive, (try? configuration.get()) != nil else { return }
        Relaunch.leaveHelper()
    }

    @objc private func checkAgain() {
        if screenCheck == .failed { screenCheck = .pending }
        refresh()
    }

    /// A system permission alone does not guarantee ScreenCaptureKit access.
    /// Check display metadata before connecting, without opening a stream.
    private func checkScreen() {
        guard MacComputer.canSeeScreen else {
            if screenCheck != .checking { screenCheck = .pending }
            return
        }
        guard screenCheck == .pending else { return }
        screenCheck = .checking
        Task {
            do {
                let content = try await MacComputer.shareableContent()
                screenCheck = content.displays.contains { $0.displayID == CGMainDisplayID() } ? .allowed : .failed
            } catch {
                screenCheck = .failed
            }
            refresh()
        }
    }

    /// Bring the panel's controls in line with what is going on.
    @objc private func refresh() {
        guard !setup.guide.dragging else { return }
        checkScreen()
        let canSee = screenCheck == .allowed
        let canControl = MacComputer.canControl
        let permissions = canSee && canControl
        setup.update(canSee: canSee, canControl: canControl)
        if permissions || !panel.isVisible {
            permissionCheck?.invalidate()
            permissionCheck = nil
        } else if permissionCheck == nil {
            permissionCheck = Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated { self?.refresh() }
            }
        }
        let ready = permissions && (try? configuration.get()) != nil
        view.instruction.isEnabled = ready && !connecting
        view.go.isEnabled = acting || (ready && !connecting)
        view.updateAction(acting: acting, connected: session != nil)
        view.listen.isEnabled = session == nil && !connecting
        view.model.isEnabled = !acting && !connecting && opening == nil
        view.end.isHidden = session == nil && !connecting
        view.end.title = connecting ? "Cancel" : "End Session"
        if !acting { approval = nil }
        updatePresentation()
        if ready, !connecting, let task = firstTask {
            firstTask = nil
            view.instruction.stringValue = task
            enter()
        }
    }

    private func updatePresentation() {
        let state: (PanelPhase, String)
        if let approval {
            view.show(.confirmation, detail: "", approval: approval, canRemember: client?.canRemember ?? false)
            resizePanel()
            return
        } else if screenCheck == .checking {
            state = (.checking, "No screen is being shared.")
        } else if screenCheck == .failed {
            state = (.error, "BlueDiver can’t access the main display. Check Screen Recording in Settings, then click Check again or reopen BlueDiver.")
        } else if !setup.isHidden {
            state = (.setup, "BlueDiver needs two permissions. Click Allow, then drag its icon into the list.")
        } else if case let .failure(error) = configuration {
            state = (.error, "\(error) Quit BlueDiver and relaunch with swift scripts/run.swift.")
        } else if let notice {
            state = (notice.phase, notice.detail)
        } else {
            state = (.ready, "Start to share this Mac’s main display.")
        }
        view.show(state.0, detail: state.1, approval: nil)
        resizePanel()
    }

    private func resizePanel() {
        let height = view.contentHeight
        guard view.frame.height != height else { return }
        let top = panel.frame.maxY
        panel.setContentSize(NSSize(width: PanelView.width, height: height))
        let bottom = panel.screen?.visibleFrame.minY ?? -CGFloat.infinity
        panel.setFrameOrigin(NSPoint(x: panel.frame.minX, y: max(bottom, top - panel.frame.height)))
    }

    /// Say what is going on, in the panel and over the screen.
    private func say(_ text: String, phase: PanelPhase? = nil) {
        showingPause = false
        notice = (phase ?? (acting ? .working : .session), text)
        log?.notice("\(text, privacy: .public)")
        updatePresentation()
        if session != nil { overlay.say(text) }
    }

    @objc private func listenToggled() {
        UserDefaults.standard.set(view.listen.state == .on, forKey: "listen")
        view.setListening(view.listen.state == .on)
        guard view.listen.state == .on, !MacMicrophone.allowed else { return }
        // macOS asks the user once; after a no, only System Settings can change it.
        view.setListening(false)
        AVCaptureDevice.requestAccess(for: .audio) { granted in
            Task { @MainActor in
                self.view.setListening(granted)
                if !granted {
                    let message = "Allow microphone access in System Settings to speak instructions."
                    self.view.listen.toolTip = message
                    self.view.listen.setAccessibilityHelp(message)
                    self.say(message, phase: .error)
                }
            }
        }
    }

    /// Use another deployment from the next instruction on. A session belongs
    /// to one deployment, so an open one ends here.
    @objc private func modelChosen() {
        guard models.indices.contains(view.model.indexOfSelectedItem) else { return }
        let choice = models[view.model.indexOfSelectedItem]
        guard choice.deployment != (try? configuration.get().model) else { return }
        UserDefaults.standard.set(choice.name, forKey: "model")
        configuration = Result { try ConnectionSetup(local: local, choice: choice) }
        view.model.toolTip = choice.deployment
        if session != nil {
            Task { await close(saying: "Session ended. The next one uses \(choice.name).") }
        } else {
            notice = nil
            refresh()
        }
    }

    // MARK: - A session

    @objc private func goPressed() {
        if acting { stopTask() } else { enter() }
    }

    /// Take what is in the field: open a session if none is open, then instruct.
    @objc private func enter() {
        let text = view.instruction.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        let listening = view.listen.state == .on && MacMicrophone.allowed
        guard view.go.isEnabled, !text.isEmpty || (session == nil && listening) else { return }
        guard opening == nil else { return }
        view.instruction.stringValue = ""
        returnKeyboard()
        opening = Task {
            defer { opening = nil }
            if session == nil, !(await open(listening: listening)) {
                view.instruction.stringValue = text
                return
            }
            guard !text.isEmpty, let client else { return }
            do {
                try await client.instruct(text)
            } catch {
                say("\(error)", phase: .error)
            }
        }
    }

    // A nonactivating panel can own the keyboard even when another app is frontmost.
    private func returnKeyboard() {
        panel.makeFirstResponder(nil)
        panel.orderOut(nil)
        panel.orderFrontRegardless()
    }

    private func open(listening: Bool) async -> Bool {
        guard case let .success(target) = configuration,
              screenCheck == .allowed, MacComputer.canSeeScreen, MacComputer.canControl else {
            refresh()
            return false
        }
        connecting = true
        notice = (.connecting, "Preparing to connect…")
        refresh()
        defer {
            connecting = false
            refresh()
        }
        do {
            let rules = try ConfirmRules(json: Data(contentsOf: rulesFile()))
            let session = try await ReactorSession.connect(setup: target, listening: listening) { message in
                await MainActor.run { self.say(message, phase: .connecting) }
            }
            self.session = session
            try Task.checkCancellation()
            guard MacComputer.canSeeScreen, MacComputer.canControl else {
                throw ClientError(description: "Screen or control access changed while connecting.")
            }
            let computer = MacComputer()
            computer.onEscape = { [weak self] in self?.stopTask() }
            computer.willClick = { [weak self] in self?.moveAway(from: $0) }
            let client = BlueDiverClient(
                session: session, computer: computer, rules: rules, microphone: listening ? MacMicrophone() : nil)
            client.show = { [weak self] in self?.show($0) }
            client.remembered = Set(UserDefaults.standard.stringArray(forKey: "allowed") ?? [])
            client.onRemember = { UserDefaults.standard.set($0.sorted(), forKey: "allowed") }
            self.client = client
            self.computer = computer
            try await client.open()
            try Task.checkCancellation()
            overlay.show()
            say(listening ? "Say what to do, or type an instruction." : "Your screen is shared. Send an instruction or end the session.")
            restartIdleLimit()
            return true
        } catch {
            await close(saying: Task.isCancelled ? "Connection cancelled." : "\(error)",
                        phase: Task.isCancelled ? .ready : .error)
            return false
        }
    }

    /// End the session, if one is open, and say why if there is something to say.
    private func close(saying text: String?, phase: PanelPhase = .ready) async {
        idle?.cancel()
        let session = self.session
        client?.close()
        self.session = nil
        client = nil
        computer = nil
        overlay.hide()
        await session?.disconnect()
        notice = text.map { (phase, $0) }
        refresh()
    }

    @objc private func endSession() {
        if connecting {
            opening?.cancel()
            say("Cancelling connection…", phase: .connecting)
            return
        }
        guard session != nil else { return }
        Task { await close(saying: "Session ended.") }
    }

    private func restartIdleLimit() {
        idle?.cancel()
        idle = Task { [weak self] in
            try? await Task.sleep(for: Self.idleLimit)
            guard !Task.isCancelled, let self, !self.acting else { return }
            await self.close(saying: "Session ended: no task for five minutes.")
        }
    }

    @objc private func stopTask() {
        guard let client, acting else { return }
        say("Stopping\u{2026}")
        Task { await client.stop() }
    }

    @objc private func answerYes() { client?.answer(true) }
    @objc private func answerAlways() { client?.answer(true, always: true) }
    @objc private func forgetAllowed() {
        UserDefaults.standard.removeObject(forKey: "allowed")
        client?.remembered = []
        say("BlueDiver will ask again about every action.", phase: session == nil ? .ready : nil)
    }
    @objc private func answerNo() { client?.answer(false) }

    private func show(_ event: BlueDiverClient.Event) {
        switch event {
        case let .status(task):
            if task.state == "acting" {
                idle?.cancel()
                say(task.detail)
            } else {
                say(task.state == "done" ? "Done. \(task.detail)" : "Stopped.")
                restartIdleLimit()
            }
            refresh()
        case let .note(text): say(text)
        case let .acting(action):
            switch action {
            case let .click(x, y, _, _, _), let .move(x, y), let .scroll(x, y, _, _), let .drag(_, _, x, y):
                if let computer { overlay.mark(computer.point(x, y)) }
            default: break
            }
        case let .asking(reason, actions):
            let request = "\(actions.joined(separator: ", then ")).\nAsking because \(reason)."
            approval = request
            log?.notice("Asking: \(request, privacy: .public)")
            updatePresentation()
            if session != nil { overlay.say(request) }
            // Receive Escape locally while approval is pending. Keep Return out of the instruction field.
            panel.makeKeyAndOrderFront(nil)
            panel.makeFirstResponder(nil)
            NSSound.beep()
        case .answered:
            approval = nil
            updatePresentation()
            if panel.isKeyWindow { returnKeyboard() }
        case let .paused(reason):
            say(reason.message, phase: .paused)
            showingPause = true
        case .resumed:
            if showingPause { say("Resuming…") }
        case .listening: say("Listening\u{2026}")
        case let .refused(why): say(why, phase: .error)
        case let .transcript(text): say("Heard: \(text)")
        case let .hearing(text): say("Hearing: \(text)")
        case let .shown(_, text): if !text.isEmpty { say(text) }
        case let .ended(why):
            // The session ended from the other side, or failed.
            if connecting {
                // Let open() clean up after the capture request finishes.
                opening?.cancel()
            } else if session != nil {
                Task { await close(saying: why ?? "The session ended.", phase: why == nil ? .ready : .error) }
            }
        }
    }

    /// Move the panel from under a point the model is about to click, given
    /// in screen coordinates with the origin at the top left.
    private func moveAway(from point: CGPoint) {
        guard let screen = NSScreen.screens.first else { return }
        let spot = NSPoint(x: point.x, y: screen.frame.maxY - point.y)
        guard panel.isVisible, panel.frame.insetBy(dx: -8, dy: -8).contains(spot) else { return }
        let visible = (panel.screen ?? screen).visibleFrame
        let left = spot.x > visible.midX
        panel.setFrameOrigin(NSPoint(x: left ? visible.minX + 20 : visible.maxX - panel.frame.width - 20, y: panel.frame.minY))
    }
}
