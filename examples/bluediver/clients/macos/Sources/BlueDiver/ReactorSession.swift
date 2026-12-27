import Foundation
import BlueDiverKit
import Reactor

/// A session with a BlueDiver model on Reactor, with the screen published, and
/// the microphone too when the session is to listen.
final class ReactorSession: Session {
    let messages: AsyncStream<Data>
    private let feed: AsyncStream<Data>.Continuation
    private let reactor: Reactor
    private var screen: Track?
    private var mic: Track?
    private var subscriptions: [Subscription] = []

    static func connect(
        setup: ConnectionSetup, listening: Bool, progress: (String) async -> Void = { _ in }
    ) async throws -> ReactorSession {
        let session = try await setup.connect(progress: progress) {
            let reactor = try await setup.makeReactor()
            try Task.checkCancellation()
            let session = ReactorSession(reactor)
            do {
                try await reactor.connect()
                return session
            } catch {
                await session.disconnect()
                throw error
            }
        }
        let reactor = session.reactor
        do {
            try Task.checkCancellation()
            let screen = try reactor.track("screen")
            try await screen.publish()
            session.screen = screen
            if listening {
                let mic = try reactor.track("mic")
                try await mic.publish()
                session.mic = mic
            } else {
                try await reactor.sendCommand("set_listening", ["listening": false])
            }
        } catch {
            await session.disconnect()
            throw error
        }
        return session
    }

    private init(_ reactor: Reactor) {
        self.reactor = reactor
        (messages, feed) = AsyncStream.makeStream(of: Data.self)
        let feed = self.feed
        subscriptions.append(
            reactor.onMessage { message in
                if let json = try? JSONEncoder().encode(message) { feed.yield(json) }
            })
        // Only a session that was ready can end; before that it is still connecting.
        let wasReady = Flag()
        subscriptions.append(
            reactor.onStatus { status in
                if status == .ready { wasReady.set() } else if status == .disconnected, wasReady.isSet { feed.finish() }
            })
    }

    func nowMicros() -> Int64 { Reactor.timeMicros() }

    func send(_ command: String, _ arguments: [String: String]) async throws {
        try await reactor.sendCommand(command, .object(arguments.mapValues { .string($0) }))
    }

    func push(_ frame: Frame) {
        // A frame that cannot be sent, because the session is ending, is one the model does not need.
        try? screen?.pushFrame(
            frame.pixels, width: UInt32(frame.width), height: UInt32(frame.height), captureTimeUs: frame.capturedAtUs)
    }

    func push(audio samples: [Int16]) {
        try? mic?.pushFrame(samples, sampleRate: 16_000)
    }

    /// End the session. A hosted one holds a GPU until this is called.
    func disconnect() async {
        subscriptions = []
        try? await reactor.disconnect()
        feed.finish()
    }
}

private final class Flag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func set() { lock.withLock { value = true } }
    var isSet: Bool { lock.withLock { value } }
}
