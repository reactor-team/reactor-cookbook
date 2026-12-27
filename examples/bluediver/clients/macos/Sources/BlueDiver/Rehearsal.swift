import Foundation
import BlueDiverKit

/// Run one task on the desktop in memory, through a real session, and print what happened.
///
///     BlueDiver --rehearse [--hosted] [--answer yes|no] [--stop-after <seconds>]
///              [--touch-after <seconds>] [--keyboard password|elsewhere|unknown]
///              [--speak <file.wav>@<seconds>[,...]] [--answer-aloud <file.wav>]
///              [--timeout <seconds>] ["<instruction>"]
///
/// It needs no permissions and touches nothing. `--stop-after` stops the task
/// as the Stop button would, `--touch-after` plays a user taking the mouse, and
/// `--keyboard` says where the keyboard is when the model types. `--speak`
/// plays recordings into the microphone track at the given times, and
/// `--answer-aloud` plays one when a question is asked; recordings are mono,
/// 16-bit, 16 kHz. With no instruction, the task is whatever is spoken.
@MainActor
func rehearse(_ arguments: [String]) async -> Int32 {
    var options: [String: String] = [:]
    var words: [String] = []
    var rest = arguments[...]
    while let argument = rest.popFirst() {
        if argument == "--hosted" {
            options[argument] = "yes"
        } else if argument.hasPrefix("--"), let value = rest.popFirst() {
            options[argument] = value
        } else {
            words.append(argument)
        }
    }
    let spoken = (options["--speak"] ?? "").split(separator: ",").compactMap { part -> (URL, Double)? in
        let pieces = part.split(separator: "@")
        guard pieces.count == 2, let at = Double(pieces[1]) else { return nil }
        return (URL(fileURLWithPath: String(pieces[0])), at)
    }
    let aloud = options["--answer-aloud"].map { URL(fileURLWithPath: $0) }
    guard words.first != nil || !spoken.isEmpty else {
        print("Give an instruction, such as \"Click the red square\", or a recording of one with --speak.")
        return 2
    }
    do {
        let rules = try ConfirmRules(json: Data(contentsOf: rulesFile()))
        let voice = spoken.isEmpty && aloud == nil ? nil : RecordedVoice()
        let setup = try ConnectionSetup(local: options["--hosted"] == nil)
        let session = try await ReactorSession.connect(setup: setup, listening: voice != nil) { print($0) }
        let computer = SyntheticComputer()
        switch options["--keyboard"] {
        case "password": computer.typing = .secure
        case "elsewhere": computer.typing = .other("a button")
        case "unknown": computer.typing = .unknown
        default: break
        }
        let client = BlueDiverClient(session: session, computer: computer, rules: rules, microphone: voice)
        client.answerAll = aloud == nil ? options["--answer"].map { $0 == "yes" } ?? false : nil
        let began = Date()
        func elapsed() -> String { String(format: "%6.2f s", Date().timeIntervalSince(began)) }
        var atSpeech: Int?, atStop: Int?, ended: TaskStatus?
        client.show = { event in
            print(elapsed(), event)
            switch event {
            case .listening: atSpeech = computer.actions.count
            case .asking: if let aloud { try? voice?.say(aloud) }
            case let .status(status) where status.state != "acting": ended = status
            default: break
            }
        }
        try await client.open()
        for (recording, after) in spoken {
            Task {
                try? await Task.sleep(for: .seconds(after))
                print(elapsed(), "saying \(recording.lastPathComponent)")
                try? voice?.say(recording)
            }
        }
        if let after = options["--stop-after"].flatMap(Double.init) {
            Task {
                try? await Task.sleep(for: .seconds(after))
                atStop = computer.actions.count
                print(elapsed(), "stop, after \(computer.actions.count) actions")
                await client.stop()
            }
        }
        if let after = options["--touch-after"].flatMap(Double.init) {
            Task {
                try? await Task.sleep(for: .seconds(after))
                print(elapsed(), "the user takes the mouse")
                computer.userTakesPointer()
            }
        }
        var failure: Error?
        let limit = options["--timeout"].flatMap(Double.init) ?? 60
        do {
            if let instruction = words.first {
                ended = try await client.run(instruction, timeout: .seconds(limit))
            } else {
                while ended == nil, Date().timeIntervalSince(began) < limit { try await Task.sleep(for: .milliseconds(50)) }
                if ended == nil { throw ClientError(description: "No spoken task ended in \(Int(limit)) s.") }
            }
        } catch {
            failure = error
        }
        // Long enough for anything the model sent late to have arrived and been refused.
        try? await Task.sleep(for: .seconds(1))
        client.close()
        await session.disconnect()
        if let ended { print("task \(ended.task) \(ended.state): \(ended.detail)") }
        print("\(client.handled.count) chunks: \(client.handled.map(\.outcome.rawValue))")
        print("\(computer.actions.count) actions run, \(computer.hits) on the square")
        if let atStop { print("\(computer.actions.count - atStop) actions run after stop") }
        if let atSpeech { print("\(computer.actions.count - atSpeech) actions run after speech last began") }
        if let failure { throw failure }
        return 0
    } catch {
        print("failed: \(error)")
        return 1
    }
}

/// A microphone that is quiet until it is given a recording to play.
private final class RecordedVoice: Microphone, @unchecked Sendable {
    private let lock = NSLock()
    private var waiting: [Int16] = []
    private var timer: DispatchSourceTimer?

    /// Queue a recording: a WAV file, mono, 16-bit, 16 kHz.
    func say(_ file: URL) throws {
        let data = try Data(contentsOf: file)
        guard let start = data.range(of: Data("data".utf8))?.upperBound, data.count >= start + 4 else {
            throw ClientError(description: "\(file.lastPathComponent) is not a WAV file.")
        }
        let samples = data[(start + 4)...].withUnsafeBytes { raw in
            (0..<raw.count / 2).map { raw.loadUnaligned(fromByteOffset: $0 * 2, as: Int16.self) }
        }
        lock.withLock { waiting += samples }
    }

    func start(deliver: @escaping @Sendable ([Int16]) -> Void) throws {
        let timer = DispatchSource.makeTimerSource(queue: DispatchQueue(label: "inc.reactor.bluediver.voice"))
        timer.schedule(deadline: .now(), repeating: .milliseconds(50))
        timer.setEventHandler { [self] in
            // A twentieth of a second at a time, as a microphone delivers it.
            let block = lock.withLock {
                let count = min(800, waiting.count)
                let block = Array(waiting.prefix(count)) + Array(repeating: 0, count: 800 - count)
                waiting.removeFirst(count)
                return block
            }
            deliver(block)
        }
        timer.resume()
        self.timer = timer
    }

    func stop() {
        timer?.cancel()
        timer = nil
    }
}

/// `confirm_rules.json`: beside the app's resources when bundled, else in the repository.
func rulesFile() -> URL {
    if let bundled = Bundle.main.url(forResource: "confirm_rules", withExtension: "json") { return bundled }
    return URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("../../../../shared/confirm_rules.json").standardizedFileURL
}
