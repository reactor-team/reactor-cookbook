import Foundation
import BlueDiverKit
import Reactor

/// A deployment the user can choose, and the short name it is chosen by.
struct ModelChoice: Equatable {
    let name: String
    let deployment: String

    /// The deployments `BLUEDIVER_MODELS` lists, such as
    /// `flashcua=your-org/bluediver-flashcua,holo4=your-org/bluediver`. The first
    /// is the default. Without it, `BLUEDIVER_MODEL` names the one there is.
    static func all(_ environment: [String: String]) throws -> [ModelChoice] {
        var choices: [ModelChoice] = []
        for entry in (environment["BLUEDIVER_MODELS"] ?? "").split(separator: ",") {
            let parts = entry.split(separator: "=", omittingEmptySubsequences: false)
                .map { $0.trimmingCharacters(in: .whitespaces) }
            if parts == [""] { continue }
            guard parts.count == 2, !parts[0].isEmpty, isDeployment(parts[1]),
                  !choices.contains(where: { $0.name == parts[0] }) else {
                throw ClientError(description: "Set BLUEDIVER_MODELS to name=owner/name,name=owner/name.")
            }
            choices.append(ModelChoice(name: parts[0], deployment: parts[1]))
        }
        if choices.isEmpty, let model = environment["BLUEDIVER_MODEL"] {
            guard isDeployment(model) else { throw ClientError(description: "Set BLUEDIVER_MODEL to owner/name.") }
            choices = [ModelChoice(name: model, deployment: model)]
        }
        guard !choices.isEmpty else {
            throw ClientError(description: "Set BLUEDIVER_MODELS to name=owner/name, or BLUEDIVER_MODEL to owner/name.")
        }
        return choices
    }

    private static func isDeployment(_ name: String) -> Bool {
        let parts = name.split(separator: "/", omittingEmptySubsequences: false)
        return parts.count == 2 && parts.allSatisfy { !$0.isEmpty } && !name.contains(where: \.isWhitespace)
    }
}

/// Check local configuration without contacting Reactor or starting a session.
struct ConnectionSetup {
    let model: String
    private let key: String?
    var destination: String { key == nil ? "local runtime" : model }

    /// - Parameter choice: The deployment to use, or `nil` for the default.
    init(local: Bool, choice: ModelChoice? = nil,
         environment: [String: String] = ProcessInfo.processInfo.environment) throws {
        if local {
            model = environment["BLUEDIVER_MODEL"] ?? "bluediver"
            key = nil
            return
        }
        let chosen = try choice ?? ModelChoice.all(environment)[0]
        guard let value = environment["REACTOR_API_KEY"], !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ClientError(description: "Set REACTOR_API_KEY to a key with access to this model.")
        }
        model = chosen.deployment
        key = value
    }

    func makeReactor() async throws -> Reactor {
        if let key { return try await Reactor(model: model, apiKey: key) }
        return try Reactor(model: model, local: true)
    }

    /// Only repeat initial connection attempts. A failed attempt must clean up
    /// before throwing. No tracks, commands or desktop actions run in this loop.
    func connect<T>(
        progress: (String) async -> Void,
        sleep: (Duration) async throws -> Void = { try await Task.sleep(for: $0) },
        attempt: () async throws -> T
    ) async throws -> T {
        var retries = 0
        while true {
            try Task.checkCancellation()
            await progress("Connecting to \(destination) (attempt \(retries + 1) of 3)…")
            try Task.checkCancellation()
            do {
                return try await attempt()
            } catch let error as ReactorError {
                try Task.checkCancellation()
                if error.status == 401 || error.status == 403 || error.code == .unauthorized {
                    throw ClientError(description: "Access denied for \(destination). Check your key and project access, then relaunch.")
                }
                let limited = error.status == 429 || error.code == .rateLimited
                if let status = error.status, (400..<500).contains(status), status != 408 && status != 429 {
                    throw error
                }
                guard limited || error.recoverable else { throw error }
                let reason = limited ? "Reactor limited requests (429)." : "Temporary connection failure."
                let hint = error.retryAfterMS ?? 0
                guard retries < 2, hint.isFinite, hint <= 15_000 else {
                    throw ClientError(description: "\(reason) Could not connect to \(destination). Check deployment status and try again later.")
                }
                let seconds = max(retries == 0 ? 2 : 4, Int(max(0, hint / 1000).rounded(.up)))
                retries += 1
                await progress("\(reason) Retrying in \(seconds) seconds.")
                try await sleep(.seconds(seconds))
            }
        }
    }
}
