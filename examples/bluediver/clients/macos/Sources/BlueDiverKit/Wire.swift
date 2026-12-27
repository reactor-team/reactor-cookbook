import Foundation

/// One picture of the screen: blue, green, red, alpha per pixel, stamped with
/// when it was captured on the session's clock.
public struct Frame: Sendable {
    public let pixels: Data
    public let width: Int
    public let height: Int
    public let capturedAtUs: Int64

    public init(pixels: Data, width: Int, height: Int, capturedAtUs: Int64) {
        self.pixels = pixels
        self.width = width
        self.height = height
        self.capturedAtUs = capturedAtUs
    }
}

/// One action from the model. Coordinates run from 0 to 1000 across the frame
/// the client published, origin top-left.
public enum Action: Equatable, Sendable {
    case click(x: Int, y: Int, label: String, right: Bool, count: Int)
    case move(x: Int, y: Int)
    case drag(x: Int, y: Int, x2: Int, y2: Int)
    /// `dx` and `dy` in wheel notches, positive `dy` up.
    case scroll(x: Int, y: Int, dx: Int, dy: Int)
    case type(text: String)
    case key(keys: String)
    case wait(ms: Int)
    /// Something to show and never to run, such as `done`.
    case shown(kind: String, text: String)

    /// Whether the action moves the pointer or presses keys.
    public var isInput: Bool {
        switch self {
        case .wait, .shown: return false
        default: return true
        }
    }

    /// A few plain words for the person asked to allow it.
    public var summary: String {
        switch self {
        case let .click(_, _, label, right, count):
            let how = right ? "Right-click" : count > 1 ? "Double-click" : "Click"
            return label.isEmpty ? how : "\(how) \u{201C}\(label)\u{201D}"
        case .move: return "Move the pointer"
        case .drag: return "Drag"
        case .scroll: return "Scroll"
        case let .type(text): return "Type \u{201C}\(text)\u{201D}"
        case let .key(keys): return "Press \(keys)"
        case let .wait(ms): return "Wait \(ms) ms"
        case let .shown(kind, text): return text.isEmpty ? kind : text
        }
    }

    /// Read one action object of an `actions` message.
    ///
    /// - Throws: `WireError` when a field the kind needs is missing or of the wrong type.
    public init(_ object: [String: Any]) throws {
        guard let kind = object["kind"] as? String else { throw WireError("an action has no kind") }
        func int(_ key: String) throws -> Int {
            guard let number = object[key] as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else {
                throw WireError("\(kind) has no number \(key)")
            }
            return Int(number.doubleValue.rounded())
        }
        func text(_ key: String) throws -> String {
            guard let value = object[key] as? String else { throw WireError("\(kind) has no text \(key)") }
            return value
        }
        switch kind {
        case "click":
            self = .click(
                x: try int("x"), y: try int("y"), label: object["label"] as? String ?? "",
                right: object["button"] as? String == "right",
                count: (object["count"] as? NSNumber)?.intValue ?? 1)
        case "move": self = .move(x: try int("x"), y: try int("y"))
        case "drag": self = .drag(x: try int("x"), y: try int("y"), x2: try int("x2"), y2: try int("y2"))
        case "scroll": self = .scroll(x: try int("x"), y: try int("y"), dx: try int("dx"), dy: try int("dy"))
        case "type": self = .type(text: try text("text"))
        case "key": self = .key(keys: try text("keys"))
        case "wait": self = .wait(ms: try int("ms"))
        default: self = .shown(kind: kind, text: object["text"] as? String ?? "")
        }
    }
}

public struct WireError: Error, CustomStringConvertible {
    public let description: String
    init(_ description: String) { self.description = description }
}

/// One `actions` message: actions to run in order, then echo.
public struct Chunk: Sendable {
    public let step: Int
    public let task: Int
    public let note: String
    /// The model thinks the chunk is hard to undo.
    public let confirm: Bool
    /// `nil` when an action could not be read. Such a chunk is echoed as failed.
    public let actions: [Action]?
}

/// Where the session's task stands.
public struct TaskStatus: Equatable, Sendable {
    public let task: Int
    /// `idle`, `acting` or `done`.
    public let state: String
    public let detail: String
}

/// A message from the model, as far as this client reads them.
public enum Message: Sendable {
    case actions(Chunk)
    case status(TaskStatus)
    case transcript(String)
    /// What the user has said so far of an utterance that has not ended.
    case hearing(String)
    /// The user said yes or no aloud to the chunk numbered `step`.
    case approval(step: Int, approved: Bool)

    /// Read one message as the session delivers it: `{"type": ..., "data": {...}}`.
    /// `nil` for a type this client does not act on.
    public init?(json: Data) {
        guard let root = try? JSONSerialization.jsonObject(with: json) as? [String: Any],
            let type = root["type"] as? String
        else { return nil }
        let data = root["data"] as? [String: Any] ?? [:]
        // Every number in a message arrives as a float, whole or not.
        func int(_ key: String) -> Int { Int(((data[key] as? NSNumber)?.doubleValue ?? 0).rounded()) }
        switch type {
        case "actions":
            let raw = data["actions"] as? [[String: Any]]
            self = .actions(
                Chunk(
                    step: int("step"), task: int("task"), note: data["note"] as? String ?? "",
                    confirm: data["confirm"] as? Bool ?? false,
                    actions: raw.flatMap { objects in try? objects.map(Action.init) }))
        case "task_status":
            self = .status(
                TaskStatus(
                    task: int("task"), state: data["state"] as? String ?? "idle", detail: data["detail"] as? String ?? ""))
        case "transcript":
            let text = data["text"] as? String ?? ""
            self = data["partial"] as? Bool == true ? .hearing(text) : .transcript(text)
        case "approval":
            self = .approval(step: int("step"), approved: data["approved"] as? Bool ?? false)
        default:
            return nil
        }
    }
}

/// How a chunk went, as the model is told in the echo.
public enum Outcome: String, Sendable {
    case ok, denied, interrupted, held, failed
}
