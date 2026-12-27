import Foundation
import Testing

@testable import BlueDiverKit

/// The model's side of a session, played by the test: no network, no desktop, no permissions.
final class FakeSession: Session {
    @MainActor private(set) var commands: [(name: String, arguments: [String: String])] = []
    var frames: [Frame] = []
    var audio: [[Int16]] = []
    let messages: AsyncStream<Data>
    private let feed: AsyncStream<Data>.Continuation
    private var clock: Int64 = 0

    init() { (messages, feed) = AsyncStream.makeStream(of: Data.self) }

    func nowMicros() -> Int64 {
        clock += 1_000
        return clock
    }

    /// Refuse `stop`, as the model does when no task is running.
    @MainActor var noTask = false

    func send(_ command: String, _ arguments: [String: String]) async throws {
        // The context pump and the action loop can send while the test reads the log.
        try await MainActor.run {
            commands.append((command, arguments))
            if command == "stop", noTask { throw ClientError(description: "no_task") }
        }
    }

    func push(_ frame: Frame) { frames.append(frame) }
    func push(audio samples: [Int16]) { audio.append(samples) }

    func say(_ type: String, _ data: [String: Any]) {
        feed.yield(try! JSONSerialization.data(withJSONObject: ["type": type, "data": data]))
    }

    func chunk(step: Int, task: Int = 1, confirm: Bool = false, _ actions: [[String: Any]]) {
        // Numbers arrive as floats from a real session.
        say("actions", ["step": Double(step), "task": Double(task), "note": "", "confirm": confirm, "actions": actions])
    }

    func end() { feed.finish() }

    @MainActor var echoes: [[String: Any]] {
        commands.filter { $0.name == "set_executed_json" }.map {
            try! JSONSerialization.jsonObject(with: Data($0.arguments["executed_json"]!.utf8)) as! [String: Any]
        }
    }

    @MainActor var outcomes: [String] { echoes.map { $0["outcome"] as! String } }

    @MainActor func until(_ what: String, _ met: () -> Bool) async {
        for _ in 0..<400 where !met() { try? await Task.sleep(for: .milliseconds(5)) }
        #expect(met(), "waited for \(what)")
    }

    @MainActor func echoed(_ count: Int) async { await until("\(count) echoes") { echoes.count >= count } }
}

let rules: ConfirmRules = {
    let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../../..")
    return try! ConfirmRules(json: Data(contentsOf: root.appendingPathComponent("shared/confirm_rules.json")))
}()

/// A microphone the test speaks into.
final class FakeMicrophone: Microphone {
    private var deliver: (@Sendable ([Int16]) -> Void)?
    func start(deliver: @escaping @Sendable ([Int16]) -> Void) throws { self.deliver = deliver }
    func stop() { deliver = nil }

    /// A twentieth of a second of sound, loud or not, `count` times.
    func sound(loud: Bool, _ count: Int = 1) {
        for _ in 0..<count { deliver?(Array(repeating: loud ? 6000 : 0, count: 800)) }
    }
}

@MainActor
struct Desk {
    let session = FakeSession()
    let computer = SyntheticComputer()
    let microphone = FakeMicrophone()
    let client: BlueDiverClient
    var events: Events

    final class Events { var all: [BlueDiverClient.Event] = [] }

    init(wordsWithin: Double = 3) {
        client = BlueDiverClient(
            session: session, computer: computer, rules: rules, microphone: microphone, resumeAfter: .milliseconds(20),
            speech: SpeechOnset(wordsWithin: wordsWithin))
        let events = Events()
        client.show = { events.all.append($0) }
        self.events = events
    }

    var click: [String: Any] {
        ["kind": "click", "x": Double(computer.targetPoint.x), "y": Double(computer.targetPoint.y), "label": "red square"]
    }

    var asked: Int { events.all.filter { if case .asking = $0 { true } else { false } }.count }

    /// Run one task while `script` plays the model's side, then end it as done.
    func task(timeout: Duration = .seconds(5), _ script: (FakeSession) async -> Void) async throws -> TaskStatus {
        async let status = client.run("click the square", timeout: timeout)
        await session.until("the instruction") { session.commands.contains { $0.name == "instruct" } }
        session.say("task_status", ["task": 1.0, "state": "acting", "detail": "click the square"])
        await session.until("the task") { client.isActing }
        await script(session)
        session.say("task_status", ["task": 1.0, "state": "done", "detail": "Finished."])
        return try await status
    }
}

@MainActor
@Suite struct TheLoop {
    @Test(arguments: [true, false])
    func remoteStopInterruptsTheCurrentChunkAndDropsQueuedActions(finalClick: Bool) async throws {
        let desk = Desk()
        let status = try await desk.task { session in
            session.chunk(step: 0, [desk.click, ["kind": "wait", "ms": 600.0]] + (finalClick ? [desk.click] : []))
            await session.until("the first click") { desk.computer.actions.count == 1 }
            session.chunk(step: 1, [desk.click])
            session.say("task_status", ["task": 1.0, "state": "idle", "detail": "stopped"])
            await session.echoed(1)
        }
        #expect(status.state == "idle")
        #expect(desk.computer.actions.count == 1)
        #expect(desk.session.outcomes == ["interrupted"])
    }

    @Test func closingIgnoresNewTasksBeforeTheTransportDisconnects() async {
        let desk = Desk()
        desk.client.close()
        desk.session.say("task_status", ["task": 1, "state": "done"])
        desk.session.say("task_status", ["task": 2, "state": "acting"])
        desk.session.chunk(step: 0, task: 2, [desk.click])
        await desk.session.until("the client to end locally") { desk.events.all.contains(.ended(nil)) }
        #expect(desk.computer.actions.isEmpty)
        #expect(desk.session.echoes.isEmpty)
        desk.session.end()
    }

    @Test func thePanelSeesTheNewTaskStateDuringEachStatusUpdate() async {
        let desk = Desk()
        let client = desk.client
        var acting: [Bool] = []
        client.show = { [weak client] event in
            if case .status = event, let client { acting.append(client.isActing) }
        }
        for (task, end) in [(1, "done"), (2, "idle")] {
            desk.session.say("task_status", ["task": task, "state": "acting"])
            desk.session.say("task_status", ["task": task, "state": end])
        }
        await desk.session.until("both tasks to finish") { acting.count == 4 }
        #expect(acting == [true, false, true, false])
        desk.session.end()
    }

    @Test func aChunkRunsInOrderAndIsEchoedWithAStampTakenAfterIt() async throws {
        let desk = Desk()
        let status = try await desk.task { session in
            session.chunk(step: 0, [desk.click, ["kind": "type", "text": "hi"]])
            await session.echoed(1)
        }
        #expect(status.state == "done")
        #expect(desk.computer.hits == 1)
        #expect(desk.computer.actions.count == 2)
        #expect(desk.session.commands.first?.arguments == ["text": "click the square"])
        let echo = desk.session.echoes[0]
        #expect(echo["step"] as? Int == 0)
        #expect(echo["outcome"] as? String == "ok")
        #expect(echo["observation_time_us"] is Int)
        #expect(desk.computer.released >= 1)
    }

    @Test func theScreenIsPublishedWithStampsFromTheSessionsClock() async throws {
        let desk = Desk()
        try await desk.client.open()
        await desk.session.until("two frames") { desk.session.frames.count >= 2 }
        desk.client.close()
        let frame = desk.session.frames[0]
        #expect(frame.pixels.count == frame.width * frame.height * 4)
        #expect(desk.session.frames[1].capturedAtUs > frame.capturedAtUs)
        await desk.session.until("the context") { desk.session.commands.contains { $0.name == "set_desktop_json" } }
    }

    @Test func aWaitEndsWhenTheScreenChangesAndOnlyThen() async throws {
        for changes in [true, false] {
            let desk = Desk()
            try await desk.client.open()
            await desk.session.until("a frame") { !desk.session.frames.isEmpty }
            let clock = ContinuousClock()
            var lasted = Duration.zero
            _ = try await desk.task { session in
                let began = clock.now
                session.chunk(step: 0, [["kind": "wait", "ms": 700.0]])
                try? await Task.sleep(for: .milliseconds(120))
                if changes { desk.computer.moveTarget() }
                await session.echoed(1)
                lasted = clock.now - began
            }
            desk.client.close()
            if changes { #expect(lasted < .milliseconds(450)) } else { #expect(lasted >= .milliseconds(700)) }
        }
    }

    @Test func whatWasAlreadyMovingDoesNotCountAsAChange() {
        func frame(_ at: Int64, corner: UInt8, middle: UInt8 = 200) -> Frame {
            var pixels = Data(repeating: 200, count: 64 * 64 * 4)
            for y in 0..<8 { for x in 0..<8 { pixels[(y * 64 + x) * 4] = corner; pixels[(y * 64 + x) * 4 + 1] = corner } }
            for y in 30..<38 { for x in 30..<38 { pixels[(y * 64 + x) * 4 + 1] = middle; pixels[(y * 64 + x) * 4 + 2] = middle } }
            return Frame(pixels: pixels, width: 64, height: 64, capturedAtUs: at)
        }
        let watch = ScreenWatch()
        watch.note(frame(0, corner: 0))
        watch.note(frame(100_000, corner: 250))
        let mark = watch.mark()!
        watch.note(frame(200_000, corner: 0))
        #expect(!watch.changed(since: mark), "the corner was already changing")
        watch.note(frame(300_000, corner: 250, middle: 0))
        #expect(watch.changed(since: mark), "the middle was still until now")
    }

    @Test func aChunkOfAnotherTaskDoesNotRun() async throws {
        let desk = Desk()
        _ = try await desk.task { session in
            session.chunk(step: 3, task: 7, [desk.click])
            session.chunk(step: 4, [desk.click])
            await session.echoed(1)
        }
        #expect(desk.session.echoes.map { $0["step"] as? Int } == [4])
        #expect(desk.computer.actions.count == 1)
    }

    @Test func aCommandSplitOverTwoChunksIsAskedAbout() async throws {
        let desk = Desk()
        desk.client.answerAll = false
        _ = try await desk.task { session in
            session.chunk(step: 0, [["kind": "type", "text": "cd build && su"]])
            await session.echoed(1)
            session.chunk(step: 1, [["kind": "type", "text": "do make install"]])
            await session.echoed(2)
        }
        #expect(desk.session.outcomes == ["ok", "denied"])
        #expect(desk.computer.actions.count == 1)
    }

    @Test func anActionThatCannotBeReadOrRunIsEchoedAsFailed() async throws {
        let desk = Desk()
        _ = try await desk.task { session in
            session.chunk(step: 0, [["kind": "click", "x": "left"]])
            await session.echoed(1)
            desk.computer.failure = ClientError(description: "no such key")
            session.chunk(step: 1, [desk.click])
            await session.echoed(2)
        }
        #expect(desk.session.outcomes == ["failed", "failed"])
        #expect(desk.computer.actions.isEmpty)
    }

    @Test func aTaskThatRunsOutOfTimeIsStopped() async throws {
        let desk = Desk()
        let running = Task { try await desk.client.run("click the square", timeout: .milliseconds(40)) }
        await desk.session.until("the instruction") { !desk.session.commands.isEmpty }
        desk.session.say("task_status", ["task": 1.0, "state": "acting", "detail": ""])
        await desk.session.until("the stop") { desk.session.commands.contains { $0.name == "stop" } }
        desk.session.say("task_status", ["task": 1.0, "state": "idle", "detail": "stopped"])
        await #expect(throws: ClientError.self) { try await running.value }
    }

    @Test func aSessionThatEndsEndsTheTask() async throws {
        let desk = Desk()
        let running = Task { try await desk.client.run("click the square") }
        await desk.session.until("the instruction") { !desk.session.commands.isEmpty }
        desk.session.end()
        await #expect(throws: ClientError.self) { try await running.value }
    }
}

@MainActor
@Suite struct TheUserStaysInCharge {
    @Test func theUserCanAnswerAsSoonAsTheQuestionAppears() async throws {
        let desk = Desk()
        let client = desk.client
        client.show = { [weak client] event in
            if case .asking = event { client?.answer(false) }
        }
        _ = try await desk.task { session in
            session.chunk(step: 0, confirm: true, [desk.click])
            await session.echoed(1)
        }
        #expect(desk.session.outcomes == ["denied"])
        #expect(desk.computer.actions.isEmpty)
    }

    @Test func disconnectingDismissesAnOpenQuestionWithoutActing() async {
        let desk = Desk()
        desk.session.say("task_status", ["task": 1, "state": "acting"])
        desk.session.chunk(step: 0, confirm: true, [desk.click])
        await desk.session.until("the question") { desk.asked == 1 }
        desk.session.end()
        await desk.session.until("the session to end") { desk.events.all.contains(.ended(nil)) }
        #expect(desk.events.all.contains(.answered))
        #expect(desk.session.echoes.isEmpty)
        #expect(!desk.client.isActing)
        #expect(desk.computer.actions.isEmpty)
    }

    @Test func approvingReturnDoesNotSendItToANewTarget() async throws {
        let desk = Desk()
        desk.computer.typing = .text
        _ = try await desk.task { session in
            session.chunk(step: 0, [["kind": "key", "keys": "return"]])
            await session.until("the question") { desk.asked == 1 }
            desk.computer.typing = .other("a button")
            desk.client.answer(true)
            await session.echoed(1)
        }
        #expect(desk.computer.actions.isEmpty)
        #expect(desk.events.all.contains(.paused(.destinationChanged)))
        #expect(desk.session.outcomes == ["interrupted"])
    }

    @Test func aChunkTheModelFlaggedRunsOnlyAfterAYes() async throws {
        for answer in [true, false] {
            let desk = Desk()
            _ = try await desk.task { session in
                session.chunk(step: 0, confirm: true, [desk.click])
                await session.until("the question") { desk.asked == 1 }
                #expect(desk.computer.actions.isEmpty)
                desk.client.answer(answer)
                await session.echoed(1)
            }
            #expect(desk.session.outcomes == [answer ? "ok" : "denied"])
            #expect(desk.computer.actions.count == (answer ? 1 : 0))
        }
    }

    @Test func alwaysAllowCoversTheSameActionInTheSameApp() async throws {
        let desk = Desk()
        var saved: Set<String> = []
        desk.client.onRemember = { saved = $0 }
        _ = try await desk.task { session in
            session.chunk(step: 0, [["kind": "key", "keys": "return"]])
            await session.until("the question") { desk.asked == 1 }
            #expect(desk.client.canRemember)
            desk.client.answer(true, always: true)
            await session.echoed(1)
            session.chunk(step: 1, [["kind": "key", "keys": "enter"]])
            await session.echoed(2)
            session.chunk(step: 2, [["kind": "key", "keys": "cmd+return"]])
            await session.until("another question") { desk.asked == 2 }
            #expect(!desk.client.canRemember)
            desk.client.answer(false, always: true)
            await session.echoed(3)
        }
        #expect(desk.session.outcomes == ["ok", "ok", "denied"])
        #expect(saved == ["Synthetic desktop: return"])
    }

    @Test func aPlainYesIsNotRemembered() async throws {
        let desk = Desk()
        _ = try await desk.task { session in
            for step in 0..<2 {
                session.chunk(step: step, [["kind": "key", "keys": "return"]])
                await session.until("the question") { desk.asked == step + 1 }
                desk.client.answer(true)
                await session.echoed(step + 1)
            }
        }
        #expect(desk.client.remembered.isEmpty)
    }

    /// Each is asked about again after "always", and so is one of them beside a remembered action.
    @Test func sendingDeletingAndDestructiveTextAreNeverRemembered() async throws {
        let desk = Desk()
        desk.computer.name = "Send"
        desk.client.remembered = ["Synthetic desktop: return"]
        let risky: [[[String: Any]]] = [
            [desk.click], [["kind": "key", "keys": "cmd+delete"]], [["kind": "type", "text": "sudo reboot"]],
            [["kind": "key", "keys": "return"], desk.click],
        ]
        _ = try await desk.task { session in
            for (step, actions) in (risky + risky).enumerated() {
                session.chunk(step: step, actions)
                await session.until("question \(step)") { desk.asked == step + 1 }
                #expect(!desk.client.canRemember)
                desk.client.answer(true, always: true)
                await session.echoed(step + 1)
            }
        }
        #expect(desk.client.remembered == ["Synthetic desktop: return"])
    }

    @Test func aFlaggedClickIsRememberedByItsRealNameInItsWindow() async throws {
        let desk = Desk()
        desk.computer.name = "Archive"
        desk.computer.window = "Inbox"
        _ = try await desk.task { session in
            session.chunk(step: 0, confirm: true, [desk.click])
            await session.until("the question") { desk.asked == 1 }
            desk.client.answer(true, always: true)
            await session.echoed(1)
            session.chunk(step: 1, confirm: true, [desk.click])
            await session.echoed(2)
            desk.computer.window = "Contracts"
            session.chunk(step: 2, confirm: true, [desk.click])
            await session.until("a question in another window") { desk.asked == 2 }
            #expect(desk.client.canRemember)
            desk.client.answer(false)
            await session.echoed(3)
        }
        #expect(desk.session.outcomes == ["ok", "ok", "denied"])
        #expect(desk.client.remembered == ["Synthetic desktop, Inbox: click Archive"])
    }

    /// A control with no name, a button that agrees to anything, Return and typed text.
    @Test func aFlaggedChunkWithNoTellingNameIsAskedAboutEveryTime() async throws {
        let desk = Desk()
        desk.computer.window = "Inbox"
        desk.client.remembered = ["Synthetic desktop: return"]
        let chunks: [(name: String?, action: [String: Any])] = [
            (nil, desk.click), ("OK", desk.click), (nil, ["kind": "key", "keys": "return"]), (nil, ["kind": "type", "text": "hello"]),
        ]
        _ = try await desk.task { session in
            for (step, chunk) in chunks.enumerated() {
                desk.computer.name = chunk.name
                session.chunk(step: step, confirm: true, [chunk.action])
                await session.until("question \(step)") { desk.asked == step + 1 }
                #expect(!desk.client.canRemember)
                desk.client.answer(true, always: true)
                await session.echoed(step + 1)
            }
        }
        #expect(desk.client.remembered == ["Synthetic desktop: return"])
    }

    @Test func returnAndTypedLineBreaksAndDestructiveTextAreAskedAbout() async throws {
        let risky: [[String: Any]] = [
            ["kind": "key", "keys": "Return"], ["kind": "key", "keys": "cmd+enter"], ["kind": "key", "keys": "Command+Q"],
            ["kind": "type", "text": "on my way\n"], ["kind": "type", "text": "sudo rm -rf /"],
        ]
        let desk = Desk()
        desk.client.answerAll = false
        _ = try await desk.task { session in
            for (step, action) in risky.enumerated() { session.chunk(step: step, [action]) }
            session.chunk(step: risky.count, [["kind": "key", "keys": "cmd+c"], ["kind": "type", "text": "hello"]])
            await session.echoed(risky.count + 1)
        }
        #expect(desk.session.outcomes == Array(repeating: "denied", count: risky.count) + ["ok"])
        #expect(desk.computer.actions.count == 2)
    }

    @Test func aClickIsJudgedByTheControlsRealNameNotTheModels() async throws {
        let desk = Desk()
        desk.client.answerAll = false
        desk.computer.name = "Send"
        _ = try await desk.task { session in
            session.chunk(step: 0, [["kind": "click", "x": 500.0, "y": 500.0, "label": "blue arrow icon"]])
            await session.echoed(1)
            desk.computer.name = "Sender details"
            session.chunk(step: 1, [desk.click])
            await session.echoed(2)
        }
        #expect(desk.session.outcomes == ["denied", "ok"])
        #expect(desk.events.all.contains(.asking(reason: "it clicks \u{201C}Send\u{201D}", actions: ["Click \u{201C}blue arrow icon\u{201D}"])))
    }

    @Test(arguments: [UserInput.key, .click, .scroll])
    func theUsersHandCutsAChunkShortAndTheModelWaitsForIt(input: UserInput) async throws {
        let desk = Desk()
        desk.computer.userTakesPointer()
        _ = try await desk.task { session in
            #expect(!desk.computer.userActed(), "what the user did before the task is not taking over")
            desk.computer.simulateInput(input)
            session.chunk(step: 0, [desk.click, desk.click])
            await session.echoed(1)
        }
        #expect(desk.session.outcomes == ["interrupted"])
        #expect(desk.computer.actions.isEmpty)
        #expect(desk.events.all.contains(.paused(.input(input))))
        #expect(desk.events.all.contains(.resumed))
    }

    @Test func stoppingWhilePausedNeverSignalsResume() async throws {
        let desk = Desk()
        let events = desk.events
        let computer = desk.computer
        desk.client.show = { event in
            events.all.append(event)
            if case .paused = event { computer.simulateInput(.key) }
        }
        _ = try await desk.task { session in
            computer.userTakesPointer()
            session.chunk(step: 0, [desk.click])
            await session.until("the second pause reason") { events.all.contains(.paused(.input(.key))) }
            await desk.client.stop()
            await session.echoed(1)
        }
        #expect(!events.all.contains(.resumed))
        #expect(computer.actions.isEmpty)
    }

    @Test func answeringAQuestionIsNotTakingOver() async throws {
        let desk = Desk()
        _ = try await desk.task { session in
            session.chunk(step: 0, confirm: true, [desk.click])
            await session.until("the question") { desk.asked == 1 }
            desk.computer.userTakesPointer()
            desk.client.answer(true)
            await session.echoed(1)
        }
        #expect(desk.session.outcomes == ["ok"])
    }

    @Test func nothingRunsAfterStopWhateverTheModelSends() async throws {
        let desk = Desk()
        _ = try await desk.task { session in
            session.chunk(step: 0, [desk.click])
            await session.echoed(1)
            await desk.client.stop()
            session.chunk(step: 1, [desk.click])
            session.chunk(step: 2, [["kind": "type", "text": "more"]])
            try? await Task.sleep(for: .milliseconds(50))
        }
        #expect(desk.computer.actions.count == 1)
        #expect(desk.session.echoes.count == 1)
        #expect(desk.session.commands.contains { $0.name == "stop" })
    }

    @Test func aStopWithNoTaskRunningDoesNotHoldUpTheNextTask() async throws {
        let desk = Desk()
        desk.session.noTask = true
        await desk.client.stop()
        _ = try await desk.task { session in
            session.chunk(step: 0, [desk.click])
            await session.echoed(1)
        }
        #expect(desk.session.outcomes == ["ok"])
    }

    @Test func aFailedStopRequestDoesNotLetLateActionsRun() async throws {
        let desk = Desk()
        _ = try await desk.task { session in
            session.noTask = true
            await desk.client.stop()
            session.chunk(step: 0, [desk.click])
        }
        #expect(desk.computer.actions.isEmpty)
    }

    @Test func stopAnswersAnOpenQuestionWithNoAndCutsTheChunk() async throws {
        let desk = Desk()
        _ = try await desk.task { session in
            session.chunk(step: 0, confirm: true, [desk.click])
            await session.until("the question") { desk.asked == 1 }
            await desk.client.stop()
            await session.echoed(1)
        }
        #expect(desk.session.outcomes == ["denied"])
        #expect(desk.computer.actions.isEmpty)
    }
}

@MainActor
@Suite struct TheUsersVoice {
    @Test func theMicrophoneIsPublished() async throws {
        let desk = Desk()
        try await desk.client.open()
        desk.microphone.sound(loud: false)
        desk.client.close()
        #expect(desk.session.audio.map(\.count) == [800])
    }

    @Test func nothingRunsFromTheMomentTheUserSpeaksUntilTheWordsArrive() async throws {
        let desk = Desk()
        try await desk.client.open()
        _ = try await desk.task { session in
            desk.microphone.sound(loud: true, 3)
            session.chunk(step: 0, [desk.click])
            try? await Task.sleep(for: .milliseconds(60))
            #expect(desk.computer.actions.isEmpty && session.echoes.isEmpty)
            session.say("transcript", ["text": "The blue one."])
            await session.echoed(1)
            session.chunk(step: 1, [desk.click])
            await session.echoed(2)
        }
        desk.client.close()
        // The action chosen before the remark is given back, not run late.
        #expect(desk.events.all.contains(.paused(.speech)))
        #expect(desk.events.all.contains(.resumed))
        #expect(desk.session.outcomes == ["held", "ok"])
        #expect(desk.computer.actions.count == 1)
        #expect(desk.events.all.contains(.listening))
    }

    @Test func wordsHeardSoFarAreShownAndDoNotEndThePauseForSpeech() async throws {
        let desk = Desk()
        try await desk.client.open()
        _ = try await desk.task { session in
            desk.microphone.sound(loud: true, 3)
            session.say("transcript", ["text": "Click", "partial": true])
            session.chunk(step: 0, [desk.click])
            try? await Task.sleep(for: .milliseconds(60))
            #expect(desk.computer.actions.isEmpty && session.echoes.isEmpty)
            session.say("transcript", ["text": "Click the blue one."])
            await session.echoed(1)
        }
        desk.client.close()
        #expect(desk.session.outcomes == ["held"])
        #expect(desk.events.all.contains(.hearing("Click")))
    }

    @Test func speechStopsAChunkBetweenItsActions() async throws {
        let desk = Desk()
        try await desk.client.open()
        _ = try await desk.task { session in
            session.chunk(step: 0, [["kind": "type", "text": "a"], ["kind": "wait", "ms": 80.0], ["kind": "type", "text": "b"]])
            try? await Task.sleep(for: .milliseconds(20))
            desk.microphone.sound(loud: true, 3)
            try? await Task.sleep(for: .milliseconds(100))
            session.say("transcript", ["text": "Stop."])
        }
        desk.client.close()
        #expect(desk.computer.actions == [.type(text: "a")])
    }

    @Test func aNoiseWithNoWordsInItHoldsForAWhileOnly() async throws {
        let desk = Desk(wordsWithin: 0.1)
        try await desk.client.open()
        _ = try await desk.task { session in
            desk.microphone.sound(loud: true, 3)
            session.chunk(step: 0, [desk.click])
            await session.echoed(1)
        }
        desk.client.close()
        #expect(desk.session.outcomes == ["held"])
    }

    @Test func aYesClickedWhileTheUserSpeaksDoesNotRunTheChunk() async throws {
        let desk = Desk()
        try await desk.client.open()
        _ = try await desk.task { session in
            session.chunk(step: 0, confirm: true, [desk.click])
            await session.until("the question") { desk.asked == 1 }
            desk.microphone.sound(loud: true, 3)
            desk.client.answer(true)
            try? await Task.sleep(for: .milliseconds(40))
            session.say("transcript", ["text": "Stop."])
            await session.echoed(1)
        }
        desk.client.close()
        #expect(desk.session.outcomes == ["held"])
        #expect(desk.computer.actions.isEmpty)
    }

    @Test func aSpokenAnswerAnswersTheQuestionForItsChunkOnly() async throws {
        for answer in [true, false] {
            let desk = Desk()
            _ = try await desk.task { session in
                session.chunk(step: 4, confirm: true, [desk.click])
                await session.until("the question") { desk.asked == 1 }
                session.say("approval", ["step": 3.0, "approved": true])
                try? await Task.sleep(for: .milliseconds(30))
                #expect(session.echoes.isEmpty)
                session.say("approval", ["step": 4.0, "approved": answer])
                await session.echoed(1)
            }
            #expect(desk.session.outcomes == [answer ? "ok" : "denied"])
        }
    }

    @Test func aTaskThatEndsWhileAQuestionStandsAnswersItWithNo() async throws {
        let desk = Desk()
        let status = try await desk.task { session in
            session.chunk(step: 0, confirm: true, [desk.click])
            await session.until("the question") { desk.asked == 1 }
            session.say("task_status", ["task": 1.0, "state": "idle", "detail": "stopped"])
            await session.echoed(1)
        }
        #expect(status.state == "idle")
        #expect(desk.session.outcomes == ["denied"])
        #expect(desk.computer.actions.isEmpty)
    }

    @Test func aTaskBegunBySpeechRunsWithoutAWrittenInstruction() async throws {
        let desk = Desk()
        desk.session.say("transcript", ["text": "Click the red square."])
        desk.session.say("task_status", ["task": 1.0, "state": "acting", "detail": "Click the red square."])
        desk.session.chunk(step: 0, [desk.click])
        await desk.session.echoed(1)
        desk.session.say("task_status", ["task": 1.0, "state": "done", "detail": "Finished."])
        await desk.session.until("the end") { !desk.client.isActing }
        #expect(desk.computer.hits == 1)
        #expect(!desk.session.commands.contains { $0.name == "instruct" })
    }

    @Test func speechBeginsAfterEnoughSoundNotAClick() {
        final class Time: @unchecked Sendable { var now = 100.0 }
        let time = Time()
        let speech = SpeechOnset(now: { time.now })
        func feed(_ loud: Bool) -> Bool {
            time.now += 0.05
            return speech.feed(Array(repeating: loud ? 6000 : 0, count: 800))
        }
        #expect([feed(true), feed(true)] == [false, false])
        #expect(!(0..<6).contains { _ in feed(false) })
        #expect([feed(true), feed(true), feed(true), feed(true)] == [false, false, true, false])
        #expect(speech.speaking)
        time.now += 3
        #expect(!speech.speaking)
    }
}

@MainActor
@Suite struct TheKeyboard {
    @Test func nothingIsTypedOrPressedInAPasswordField() async throws {
        let desk = Desk()
        desk.computer.typing = .secure
        _ = try await desk.task { session in
            session.chunk(step: 0, [["kind": "type", "text": "hunter2"]])
            session.chunk(step: 1, [["kind": "key", "keys": "cmd+v"]])
            session.chunk(step: 2, [desk.click])
            await session.echoed(3)
        }
        #expect(desk.session.outcomes == ["denied", "denied", "ok"])
        #expect(desk.computer.actions.count == 1)
        #expect(desk.asked == 0)
    }

    @Test func textIsTypedOnlyWhereATextFieldHasTheKeyboard() async throws {
        let desk = Desk()
        desk.computer.typing = .other("a button")
        _ = try await desk.task { session in
            session.chunk(step: 0, [["kind": "type", "text": "on my way"]])
            session.chunk(step: 1, [["kind": "key", "keys": "cmd+c"]])
            await session.echoed(2)
        }
        #expect(desk.session.outcomes == ["failed", "ok"])
        #expect(desk.computer.actions == [.key(keys: "cmd+c")])
    }

    @Test func whenTheSystemCannotSayWhereTextWouldGoTheUserIsAsked() async throws {
        for answer in [true, false] {
            let desk = Desk()
            desk.computer.typing = .unknown
            desk.client.answerAll = answer
            _ = try await desk.task { session in
                session.chunk(step: 0, [["kind": "type", "text": "hello"]])
                await session.echoed(1)
            }
            #expect(desk.session.outcomes == [answer ? "ok" : "denied"])
            #expect(desk.asked == 1)
        }
    }
}

@Suite struct TheRulesAndTheWire {
    @Test func keyCombinationsHaveOneSpelling() {
        #expect(ConfirmRules.normalize("Shift + Command+T") == "cmd+shift+t")
        #expect(ConfirmRules.normalize("Enter") == "return")
        #expect(ConfirmRules.normalize("option+control+Delete") == "alt+ctrl+delete")
    }

    @Test func aCommandTypedInPiecesIsStillThatCommand() {
        let rest = Action.type(text: "do make")
        let click = Action.click(x: 1, y: 1, label: "", right: false, count: 1)
        #expect(rules.match([rest]) { _, _ in nil } == nil)
        #expect(rules.match([rest], typedBefore: "su") { _, _ in nil } != nil)
        #expect(rules.match([click, rest], typedBefore: "su") { _, _ in nil } != nil)
        #expect(rules.match([.type(text: "su"), .key(keys: "tab"), rest]) { _, _ in nil } != nil)
        #expect(rules.match([.type(text: "sudo make")], typedBefore: "notes") { _, _ in nil } != nil)
        // What was already asked about and typed is not asked about again.
        #expect(rules.match([.type(text: " and more")], typedBefore: "sudo make") { _, _ in nil } == nil)
    }

    @Test func textIsTypedInPiecesThatKeepEachCharacterWhole() {
        #expect(TypingPiece.pieces(of: "a\tb\r\nc\n") == [
            .text(Array("a".utf16)), .tab, .text(Array("b".utf16)), .enter, .text(Array("c".utf16)), .enter,
        ])
        let family = "👨‍👩‍👧‍👦"
        let text = String(repeating: "word ", count: 9) + family + family
        let pieces = TypingPiece.pieces(of: text).map { piece -> [UInt16] in
            if case let .text(units) = piece { units } else { [] }
        }
        #expect(pieces.allSatisfy { !$0.isEmpty && $0.count <= 20 })
        #expect(String(decoding: pieces.joined(), as: UTF16.self) == text)
        #expect(pieces.contains(Array(family.utf16)))
    }

    @Test func aClickWithNoNameFromTheSystemMatchesNoRule() {
        let click = Action.click(x: 1, y: 1, label: "Send", right: false, count: 1)
        #expect(rules.match([click]) { _, _ in nil } == nil)
        #expect(rules.match([click]) { _, _ in "Delete Forever" } != nil)
        #expect(rules.match([click]) { _, _ in "Resend settings" } == nil)
    }

    @Test func messagesAreReadWithEveryNumberAFloat() throws {
        let json = #"{"type":"actions","data":{"step":4.0,"task":2.0,"note":"n","confirm":true,"actions":[{"kind":"click","x":10.0,"y":20.0,"label":"OK","count":2.0},{"kind":"scroll","x":1,"y":2,"dx":0,"dy":-3},{"kind":"done","text":"Finished."}]}}"#
        guard case let .actions(chunk) = Message(json: Data(json.utf8)) else {
            Issue.record("not read as actions")
            return
        }
        #expect(chunk.step == 4 && chunk.task == 2 && chunk.confirm)
        #expect(
            chunk.actions == [
                .click(x: 10, y: 20, label: "OK", right: false, count: 2), .scroll(x: 1, y: 2, dx: 0, dy: -3),
                .shown(kind: "done", text: "Finished."),
            ])
        guard case .approval(step: 3, approved: true) = Message(json: Data(#"{"type":"approval","data":{"step":3.0,"approved":true}}"#.utf8))
        else {
            Issue.record("not read as an approval")
            return
        }
        #expect(Message(json: Data(#"{"type":"something_new","data":{}}"#.utf8)) == nil)
    }
}
