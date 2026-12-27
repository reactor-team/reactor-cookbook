import Foundation

/// What the keyboard would type into, as the system reports it.
public enum TypingTarget: Equatable, Sendable {
    /// A field that takes text.
    case text
    /// A password field, or secure keyboard entry is on.
    case secure
    /// Something that does not take text, by its description.
    case other(String)
    /// The system could not say.
    case unknown
}

/// Only the kind of input is needed to explain a pause. Never record the key.
public enum UserInput: String, Sendable {
    case key = "a key was pressed"
    case click = "a mouse button was pressed"
    case scroll = "BlueDiver detected scrolling"
    case other = "BlueDiver detected keyboard or pointer input"
}

public enum PauseReason: Equatable, Sendable {
    case input(UserInput)
    case destinationChanged
    case speech

    public var message: String {
        switch self {
        case let .input(input):
            return "Paused because \(input.rawValue). BlueDiver resumes after one second without input."
        case .destinationChanged:
            return "Paused because keyboard focus changed after approval. BlueDiver skipped the action and will check again after one second without input."
        case .speech:
            return "Paused for speech. BlueDiver resumes after transcription or a timeout."
        }
    }
}

/// The machine the model drives.
@MainActor
public protocol Computer: AnyObject {
    /// Start delivering pictures of the screen, each stamped on `clock` with
    /// when it was captured. A still screen keeps delivering, with new stamps:
    /// the model acts only on a frame captured after its last actions ran.
    func start(clock: @escaping @Sendable () -> Int64, deliver: @escaping @Sendable (Frame) -> Void) async throws

    /// Stop delivering frames.
    func stop()

    /// Carry out one action for which `Action.isInput` is true.
    ///
    /// - Throws: `ClientError` with a reason a person can read, when the
    ///   action cannot or must not be carried out.
    func act(_ action: Action) async throws

    /// Whether the user has clicked, scrolled or pressed a key since the last call.
    /// Moving the pointer does not count.
    func userActed() -> Bool

    /// The input detected on the last positive userActed() check.
    var lastUserInput: UserInput { get }

    /// The frontmost `app` and `window`, or empty when unknown.
    func context() -> [String: String]

    /// Let go of every key and button, and cut short an action in flight.
    /// Safe to call at any time.
    func release()

    /// The real name of the control a click at this point would press, read
    /// from the system and not from the model. `nil` when it has none to give.
    func controlName(x: Int, y: Int) -> String?

    /// What the keyboard would type into right now.
    func typingTarget() -> TypingTarget

    /// Capture the keyboard destination before putting up an approval panel.
    func keyboardDestinationCheck() -> () -> Bool
}

public extension Computer {
    var lastUserInput: UserInput { .other }

    func keyboardDestinationCheck() -> () -> Bool {
        let target = typingTarget()
        return { self.typingTarget() == target }
    }
}

/// One session with a BlueDiver model, already connected, with `screen`
/// published, and `mic` too when the client is given a microphone.
public protocol Session: AnyObject {
    /// The clock frames are stamped on, in microseconds.
    func nowMicros() -> Int64
    func send(_ command: String, _ arguments: [String: String]) async throws
    func push(_ frame: Frame)
    /// Mono samples at 16 kHz.
    func push(audio samples: [Int16])
    /// Each message from the model as JSON, `{"type": ..., "data": {...}}`.
    /// Ends when the session does.
    var messages: AsyncStream<Data> { get }
}

public struct ClientError: Error, CustomStringConvertible {
    public let description: String
    public init(description: String) { self.description = description }
}

/// Drives one computer for one session: runs each chunk of actions and echoes it.
///
/// The loop is the model's contract. On each `actions` chunk the client asks
/// for confirmation if the model flagged it or a rule matches, runs the actions
/// in order, then reads the clock and echoes the chunk with that reading as
/// `observation_time_us`. The model acts next only on a frame captured at or
/// after it, so it never pairs the echo with a picture from before the actions ran.
///
/// A `wait` ends early when the screen changes, so the model, which waits when
/// it has nothing to do, sees the change at once.
///
/// The user stays in charge. `stop()` ends the task at once, with or without
/// the model's agreement. A chunk is cut short when the user clicks, scrolls
/// or presses a key, or starts to speak, long before the words are known.
/// Nothing is typed into a password field, and text is typed only where the
/// system says a text field has the keyboard.
@MainActor
public final class BlueDiverClient {
    public enum Event: Equatable {
        case status(TaskStatus)
        case note(String)
        /// An action is about to run.
        case acting(Action)
        /// The user is being asked whether a chunk may run. Answer with
        /// `answer(_:)`; with a microphone they can also say yes or no.
        case asking(reason: String, actions: [String])
        case answered
        case paused(PauseReason)
        case resumed
        /// The user has started to speak.
        case listening
        /// An action was not run, and why.
        case refused(String)
        case transcript(String)
        /// What the user has said so far, while they are still speaking.
        case hearing(String)
        case shown(kind: String, text: String)
        /// The session is over, and why when it was not ended from here.
        case ended(String?)
    }

    /// Called with what a user should see.
    public var show: (Event) -> Void = { _ in }
    /// Answer every question at once with this, for a run with no one to ask.
    public var answerAll: Bool?
    /// The actions the user chose to always allow, each in one application.
    public var remembered: Set<String> = []
    /// Called when an action is added to `remembered`, to save it.
    public var onRemember: (Set<String>) -> Void = { _ in }
    /// Whether the question being asked can be answered once for all.
    public private(set) var canRemember = false
    /// Each chunk handled, for a caller that measures.
    public private(set) var handled: [(step: Int, outcome: Outcome)] = []
    /// Whether a task is running.
    public var isActing: Bool { current != nil }

    private let session: Session
    private let computer: Computer
    private let microphone: Microphone?
    private let rules: ConfirmRules
    private let resumeAfter: Duration
    private let speech: SpeechOnset
    private let watch = ScreenWatch()
    /// The screen at the last echo: what the model had seen when it chose its next actions.
    private var echoedScreen: ScreenWatch.Mark?

    // Messages wait here to be handled in order. Answers and transcripts do
    // not wait: they are for a chunk that is being handled.
    private var inbox: [Message] = []
    private var sessionEnded = false
    private var worker: CheckedContinuation<Void, Never>?
    private var contextPump: Task<Void, Never>?

    private var current: Int?
    private var stopping = false
    private var typed = ""
    private var askedAbout: [String] = []
    private var question: (step: Int, answer: CheckedContinuation<Bool, Never>)?
    private var endOfTask: [CheckedContinuation<TaskStatus?, Never>] = []

    /// - Parameters:
    ///   - microphone: A source of speech, or `nil` to instruct in writing only.
    ///   - resumeAfter: How long the user's hands must be still, after they
    ///     took over, before the model is asked to act again.
    public init(
        session: Session, computer: Computer, rules: ConfirmRules, microphone: Microphone? = nil,
        resumeAfter: Duration = .seconds(1), speech: SpeechOnset = SpeechOnset()
    ) {
        self.session = session
        self.computer = computer
        self.microphone = microphone
        self.rules = rules
        self.resumeAfter = resumeAfter
        self.speech = speech
        Task { [weak self] in
            for await data in session.messages {
                guard let self, !self.sessionEnded else { return }
                if let message = Message(json: data) { self.receive(message) }
            }
            guard let self else { return }
            sessionEnded = true
            // The worker may be waiting for an answer instead of a message.
            interrupt()
            wake()
        }
        Task { [weak self] in await self?.work() }
    }

    /// Start publishing the screen, the microphone and the desktop's context.
    public func open() async throws {
        let session = self.session, speech = self.speech, watch = self.watch
        try await computer.start(
            clock: { session.nowMicros() },
            deliver: {
                watch.note($0)
                session.push($0)
            })
        try Task.checkCancellation()
        try microphone?.start { [weak self] samples in
            session.push(audio: samples)
            if speech.feed(samples) { Task { @MainActor in self?.show(.listening) } }
        }
        contextPump = Task { [weak self] in
            var last: [String: String]?
            while !Task.isCancelled, let self {
                let context = self.computer.context()
                if context != last, let json = try? JSONSerialization.data(withJSONObject: context) {
                    last = context
                    try? await self.session.send("set_desktop_json", ["desktop_json": String(decoding: json, as: UTF8.self)])
                }
                try? await Task.sleep(for: .milliseconds(250))
            }
        }
    }

    /// Stop publishing and let go of the computer.
    public func close() {
        contextPump?.cancel()
        sessionEnded = true
        inbox.removeAll()
        interrupt()
        wake()
        microphone?.stop()
        computer.stop()
    }

    /// Give an instruction in writing. With no task running it starts one;
    /// with one running it steers it.
    public func instruct(_ text: String) async throws {
        try await session.send("instruct", ["text": text])
    }

    /// Give an instruction and wait for its task to end.
    ///
    /// - Throws: `ClientError` when the task did not finish in `timeout` and
    ///   was stopped, or the session ended first.
    public func run(_ instruction: String, timeout: Duration = .seconds(600)) async throws -> TaskStatus {
        _ = computer.userActed()
        try await instruct(instruction)
        var timedOut = false
        let limit = Task { [weak self] in
            try await Task.sleep(for: timeout)
            timedOut = true
            await self?.stop()
        }
        defer { limit.cancel() }
        let status: TaskStatus? = sessionEnded ? nil : await withCheckedContinuation { endOfTask.append($0) }
        guard let status else { throw ClientError(description: "The session ended before the task did.") }
        if timedOut { throw ClientError(description: "The task did not finish in time and was stopped.") }
        return status
    }

    /// Stop the task now. Nothing more runs on the computer from the moment
    /// this is called, whether or not the model has heard.
    public func stop() async {
        interrupt()
        do {
            try await session.send("stop", [:])
        } catch {
            // A failed request must not let a running task resume on this Mac.
            if current == nil { stopping = false }
        }
    }

    private func interrupt() {
        stopping = true
        computer.release()
        answer(false)
    }

    /// Answer the question `Event.asking` put to the user.
    ///
    /// - Parameter always: Do not ask again for the same action in the same
    ///   application. Ignored when `canRemember` is false. A spoken yes never sets it.
    public func answer(_ approved: Bool, always: Bool = false) {
        if approved, always, canRemember, question != nil {
            remembered.formUnion(askedAbout)
            onRemember(remembered)
        }
        question?.answer.resume(returning: approved)
        question = nil
    }

    // MARK: - Messages

    private func receive(_ message: Message) {
        switch message {
        case let .approval(step, approved):
            if question?.step == step { answer(approved) }
        case let .transcript(text):
            speech.settled()
            show(.transcript(text))
        case let .hearing(text):
            // Still speaking: the words so far are shown, and the pause for speech stands.
            show(.hearing(text))
        case let .status(status):
            // A spoken stop must cut an in-flight action short before the worker
            // processes its next message. A cancelled chunk may also still be queued.
            if status.state == "idle" {
                if current == status.task { interrupt() }
                inbox.removeAll {
                    if case let .actions(chunk) = $0 { return chunk.task == status.task }
                    return false
                }
            } else if status.state != "acting", current == status.task {
                answer(false)
            }
            inbox.append(message)
            wake()
        case .actions:
            inbox.append(message)
            wake()
        }
    }

    private func wake() {
        worker?.resume()
        worker = nil
    }

    private func next() async -> Message? {
        while inbox.isEmpty {
            if sessionEnded { return nil }
            await withCheckedContinuation { worker = $0 }
        }
        return inbox.removeFirst()
    }

    private func work() async {
        var failure: String?
        while let message = await next() {
            switch message {
            case let .actions(chunk):
                // One still queued when its task was stopped must not run, now or in the next task.
                guard chunk.task == current, !stopping, !sessionEnded else { continue }
                do {
                    try await handle(chunk)
                } catch {
                    failure = "\(error)"
                }
            case let .status(status):
                if status.state == "acting" {
                    if current != status.task { _ = computer.userActed() }
                    current = status.task
                } else {
                    stopping = false
                    current = nil
                    computer.release()
                    endOfTask.forEach { $0.resume(returning: status) }
                    endOfTask = []
                }
                // The panel reads isActing synchronously to choose Stop or Send.
                show(.status(status))
            case .transcript, .hearing, .approval:
                break
            }
        }
        current = nil
        answer(false)
        endOfTask.forEach { $0.resume(returning: nil) }
        endOfTask = []
        show(.ended(failure))
    }

    // MARK: - One chunk

    private func handle(_ chunk: Chunk) async throws {
        if !chunk.note.isEmpty { show(.note(chunk.note)) }
        var outcome = Outcome.failed
        if let actions = chunk.actions {
            let computer = self.computer
            let name: (Int, Int) -> String? = { computer.controlName(x: $0, y: $1) }
            let risks = (chunk.confirm ? rules.flagged(actions, nameAt: name) : [])
                + rules.risks(actions, typedBefore: typed, nameAt: name)
            let memory = memory(of: risks.map(\.memory), inWindow: chunk.confirm)
            let reason = isRemembered(memory) ? nil : risks.first?.reason
            let usesKeyboard = actions.contains {
                switch $0 {
                case .key, .type: return true
                default: return false
                }
            }
            let check = reason != nil && usesKeyboard ? computer.keyboardDestinationCheck() : nil
            if let reason, !(await approved(chunk.step, reason, actions, memory)) {
                outcome = .denied
            } else {
                // Answering the question is not taking over.
                if reason != nil { _ = computer.userActed() }
                outcome = await execute(chunk.step, actions, check)
                typed = ConfirmRules.typedTail(typed, actions)
            }
        }
        if outcome == .held, !stopping {
            // Nothing runs until it is known what was said. The model is then
            // asked again, because these actions were chosen before it.
            show(.paused(.speech))
            while speech.speaking, !stopping { try? await Task.sleep(for: .milliseconds(20)) }
            if !stopping { show(.resumed) }
        }
        handled.append((chunk.step, outcome))
        guard !sessionEnded else { return }
        let echo = #"{"step": \#(chunk.step), "outcome": "\#(outcome.rawValue)", "observation_time_us": \#(session.nowMicros())}"#
        echoedScreen = watch.mark()
        try await session.send("set_executed_json", ["executed_json": echo])
    }

    /// Drop the interrupted actions. Ask for fresh ones only after a quiet interval.
    private func pauseForInput(_ reason: PauseReason) async -> Outcome {
        show(.paused(reason))
        while !stopping {
            try? await Task.sleep(for: resumeAfter)
            guard !stopping else { break }
            guard computer.userActed() else {
                show(.resumed)
                break
            }
            show(.paused(.input(computer.lastUserInput)))
        }
        return .interrupted
    }

    private func execute(_ step: Int, _ actions: [Action], _ check: (() -> Bool)?) async -> Outcome {
        for action in actions {
            if stopping { return .interrupted }
            switch action {
            case let .wait(ms):
                await wait(.milliseconds(ms))
                if stopping { return .interrupted }
                continue
            case let .shown(kind, text):
                show(.shown(kind: kind, text: text))
                continue
            default:
                break
            }
            if computer.userActed() { return await pauseForInput(.input(computer.lastUserInput)) }
            if speech.speaking { return .held }
            if let check, !check() {
                show(.refused("The keyboard destination changed after approval."))
                return await pauseForInput(.destinationChanged)
            }
            if let refusal = await keyboardRefusal(step, action) { return refusal }
            // A yes typed or clicked does not undo a word being spoken.
            if stopping { return .interrupted }
            if speech.speaking { return .held }
            show(.acting(action))
            do {
                try await computer.act(action)
            } catch {
                if stopping { return .interrupted }
                show(.refused(error is ClientError ? "\(error)" : "Could not \(action.summary.lowercased()): \(error)"))
                return .failed
            }
        }
        return .ok
    }

    /// Wait as the model asked, but no longer than until the screen changes
    /// or the task is stopped.
    private func wait(_ time: Duration) async {
        let clock = ContinuousClock()
        let end = clock.now + time
        // Compared with the screen at the last echo, not at the start of the
        // wait: what has appeared since the model last looked is news to it.
        let mark = echoedScreen ?? watch.mark()
        while !stopping {
            if let mark, watch.changed(since: mark) { return }
            guard clock.now < end else { return }
            try? await Task.sleep(for: min(.milliseconds(30), end - clock.now))
        }
    }

    /// Why a keyboard action must not run where the keyboard is now, or `nil` when it may.
    private func keyboardRefusal(_ step: Int, _ action: Action) async -> Outcome? {
        let typesText: Bool
        switch action {
        case .type: typesText = true
        case .key: typesText = false
        default: return nil
        }
        switch computer.typingTarget() {
        case .secure:
            show(.refused("A password field has the keyboard. Type it yourself."))
            return .denied
        case .text:
            return nil
        case let .other(what):
            guard typesText else { return nil }
            show(.refused("No text field has the keyboard (\(what)), so nothing was typed."))
            return .failed
        case .unknown:
            guard typesText else { return nil }
            let memory = memory(of: ["type without a named field"])
            if isRemembered(memory) { return nil }
            let asked = await approved(step, "the system cannot say where this text would go", [action], memory)
            if asked { _ = computer.userActed() }
            return asked ? nil : .denied
        }
    }

    /// What a yes to all of `parts` would cover in the frontmost application, or
    /// nothing when one of them must be asked about every time. What the model
    /// flagged is remembered for the window it was in, such as one web page.
    private func memory(of parts: [String?], inWindow: Bool = false) -> [String] {
        let known = parts.compactMap { $0 }
        let context = computer.context()
        guard known.count == parts.count, let app = context["app"], !app.isEmpty else { return [] }
        guard inWindow else { return known.map { "\(app): \($0)" } }
        guard let window = context["window"], !window.isEmpty else { return [] }
        return known.map { "\(app), \(window): \($0)" }
    }

    private func isRemembered(_ memory: [String]) -> Bool {
        !memory.isEmpty && remembered.isSuperset(of: memory)
    }

    private func approved(_ step: Int, _ reason: String, _ actions: [Action], _ memory: [String]) async -> Bool {
        guard !stopping else { return false }
        askedAbout = memory
        canRemember = !memory.isEmpty
        let prompt = Event.asking(reason: reason, actions: actions.map(\.summary))
        defer { show(.answered) }
        if let answerAll {
            show(prompt)
            return answerAll
        }
        return await withCheckedContinuation {
            question = (step, $0)
            show(prompt)
        }
    }
}
