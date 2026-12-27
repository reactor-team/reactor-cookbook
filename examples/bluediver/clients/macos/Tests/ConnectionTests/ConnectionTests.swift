import Testing
import Reactor
@testable import BlueDiver

private let hosted = ["BLUEDIVER_MODEL": "org/bluediver", "REACTOR_API_KEY": "test-only"]

@Test func hostedConfiguration() throws {
    for name in ["", "/", "org", "org/", "/bluediver", "a/b/c", "a/ b"] {
        var env = hosted
        env["BLUEDIVER_MODEL"] = name
        #expect(throws: (any Error).self) { try ConnectionSetup(local: false, environment: env) }
    }
    for key in [nil, "", "  "] as [String?] {
        var env = hosted
        env["REACTOR_API_KEY"] = key
        #expect(throws: (any Error).self) { try ConnectionSetup(local: false, environment: env) }
    }
    #expect(try ConnectionSetup(local: false, environment: hosted).destination == "org/bluediver")
    #expect(try ConnectionSetup(local: true, environment: [:]).destination == "local runtime")
}

@Test func aModelIsChosenByItsShortName() throws {
    var env = hosted
    env["BLUEDIVER_MODELS"] = "flashcua=org/bluediver-flashcua, holo4=org/bluediver-holo4"
    let choices = try ModelChoice.all(env)
    #expect(choices.map(\.name) == ["flashcua", "holo4"])
    #expect(try ConnectionSetup(local: false, environment: env).model == "org/bluediver-flashcua")
    #expect(try ConnectionSetup(local: false, choice: choices[1], environment: env).model == "org/bluediver-holo4")
    #expect(try ModelChoice.all(hosted) == [ModelChoice(name: "org/bluediver", deployment: "org/bluediver")])
    for listed in ["flashcua", "a=b", "=o/m", "a=o/m,a=o/n", "a=o/m=x"] {
        env["BLUEDIVER_MODELS"] = listed
        #expect(throws: (any Error).self) { try ModelChoice.all(env) }
    }
}

@Test func transientConnectionRecovers() async throws {
    let setup = try ConnectionSetup(local: false, environment: hosted)
    var delays: [Duration] = []
    var updates: [String] = []
    let result = try await setup.connect(progress: { updates.append($0) }, sleep: { delays.append($0) }) {
        switch delays.count {
        case 0: throw ReactorError(code: .rateLimited, message: "", status: 429, retryAfterMS: 2500)
        case 1: throw ReactorError(code: .networkError, message: "", recoverable: true)
        default: return 42
        }
    }
    #expect(result == 42)
    #expect(delays == [.seconds(3), .seconds(4)])
    #expect(updates.contains { $0.contains("429") })
    #expect(!updates.joined().contains("test-only"))
}

@Test func boundedAttempts() async throws {
    let setup = try ConnectionSetup(local: false, environment: hosted)
    for (failure, count) in [
        (ReactorError(code: .serverError, message: "", status: 429), 3),
        (ReactorError(code: .rateLimited, message: "", retryAfterMS: 20_000), 1),
        (ReactorError(code: .unauthorized, message: "", recoverable: true, status: 401), 1),
        (ReactorError(.notFound, ""), 1),
    ] {
        var attempts = 0
        do {
            try await setup.connect(progress: { _ in }, sleep: { _ in }) { () -> Void in
                attempts += 1
                throw failure
            }
            Issue.record("Expected a connection failure")
        } catch {
            #expect(attempts == count)
        }
    }
}

@Test func cancellingBackoffStopsFurtherAttempts() async throws {
    let setup = try ConnectionSetup(local: false, environment: hosted)
    let attempts = try await Task {
        var count = 0
        do {
            try await setup.connect(progress: { _ in }, sleep: { _ in
                withUnsafeCurrentTask { $0?.cancel() }
            }) { () -> Void in
                count += 1
                throw ReactorError(.rateLimited, "")
            }
            Issue.record("Expected cancellation")
        } catch is CancellationError {}
        return count
    }.value
    #expect(attempts == 1)
}
