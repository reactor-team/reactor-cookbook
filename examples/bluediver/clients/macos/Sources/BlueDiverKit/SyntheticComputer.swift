import Foundation

/// A desktop in memory with one red square to click, which jumps when it is hit.
///
/// It needs no permissions and touches nothing, so it is what the tests and a
/// rehearsal without the real screen drive. It checks the loop, not the model's
/// skill at real applications.
@MainActor
public final class SyntheticComputer: Computer {
    public let width: Int
    public let height: Int
    public let target: Int
    /// Every action carried out, in order.
    public private(set) var actions: [Action] = []
    /// How many clicks landed on the square.
    public private(set) var hits = 0
    public private(set) var released = 0
    public private(set) var left = 0
    public private(set) var top = 0
    /// What `typingTarget()` and `controlName(x:y:)` answer, for a test to set.
    public var typing = TypingTarget.text
    public var name: String?
    /// An error for the next `act` to throw.
    public var failure: Error?

    private var seed: UInt64
    private var userTook: UserInput?
    public private(set) var lastUserInput = UserInput.other
    private var pump: Task<Void, Never>?
    private var emit: (() -> Void)?

    public init(width: Int = 1280, height: Int = 800, target: Int = 96, seed: UInt64 = 0) {
        self.width = width
        self.height = height
        self.target = target
        self.seed = seed &+ 0x9E37_79B9_7F4A_7C15
        place()
    }

    /// The middle of the square, in the model's coordinates.
    public var targetPoint: (x: Int, y: Int) {
        (Int((Double(left) + Double(target) / 2) / Double(width) * 1000), Int((Double(top) + Double(target) / 2) / Double(height) * 1000))
    }

    /// Move the square by itself, as something appearing on a screen does.
    public func moveTarget() {
        place()
        emit?()
    }

    /// Pretend the user took the mouse.
    public func userTakesPointer() { simulateInput(.click) }

    public func simulateInput(_ input: UserInput) { userTook = input }

    public func start(clock: @escaping @Sendable () -> Int64, deliver: @escaping @Sendable (Frame) -> Void) async throws {
        emit = { [weak self] in
            guard let self else { return }
            deliver(Frame(pixels: self.picture(), width: self.width, height: self.height, capturedAtUs: clock()))
        }
        pump = Task { [weak self] in
            while !Task.isCancelled, let self {
                self.emit?()
                try? await Task.sleep(for: .milliseconds(100))
            }
        }
    }

    public func stop() {
        pump?.cancel()
        emit = nil
    }

    public func act(_ action: Action) async throws {
        if let failure {
            self.failure = nil
            throw failure
        }
        actions.append(action)
        if case let .click(x, y, _, _, _) = action {
            let px = min(width - 1, max(0, x * width / 1000)), py = min(height - 1, max(0, y * height / 1000))
            if (left..<left + target).contains(px), (top..<top + target).contains(py) {
                hits += 1
                place()
            }
        }
        emit?()
    }

    public func userActed() -> Bool {
        guard let userTook else { return false }
        self.userTook = nil
        lastUserInput = userTook
        return true
    }

    /// The title of the window in front, for a test to set.
    public var window: String?
    public func context() -> [String: String] {
        var context = ["app": "Synthetic desktop"]
        context["window"] = window
        return context
    }
    public func release() { released += 1 }
    public func controlName(x: Int, y: Int) -> String? { name }
    public func typingTarget() -> TypingTarget { typing }

    private func place() {
        func next(_ bound: Int) -> Int {
            seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Int((seed >> 33) % UInt64(bound))
        }
        left = next(width - target)
        top = next(height - target)
    }

    private func picture() -> Data {
        var pixels = Data(repeating: 235, count: width * height * 4)
        pixels.withUnsafeMutableBytes { raw in
            let bytes = raw.bindMemory(to: UInt8.self)
            for row in top..<top + target {
                for column in left..<left + target {
                    let at = (row * width + column) * 4
                    bytes[at] = 30
                    bytes[at + 1] = 30
                    bytes[at + 2] = 220
                    bytes[at + 3] = 255
                }
            }
        }
        return pixels
    }
}
