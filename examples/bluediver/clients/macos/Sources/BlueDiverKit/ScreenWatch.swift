import Foundation

/// Notices that the screen has changed, so a `wait` can end early.
///
/// The model waits when it has nothing to do, and would otherwise learn of a
/// change only when the wait is over. Frames are compared as a grid of mean
/// brightness. A cell that changed more than once in the last `movingFor`
/// seconds, such as a video or a blinking cursor, is not counted.
public final class ScreenWatch: @unchecked Sendable {
    static let side = 32
    static let tolerance: Float = 2.0
    static let movingFor: Int64 = 1_200_000

    /// The screen as it was at one moment.
    public struct Mark {
        let grid: [Float]
    }

    private let lock = NSLock()
    private var seen: [(at: Int64, grid: [Float])] = []

    public init() {}

    /// Take note of a frame on its way to the model.
    public func note(_ frame: Frame) {
        let grid = Self.grid(frame)
        lock.withLock {
            seen.append((frame.capturedAtUs, grid))
            seen.removeAll { $0.at < frame.capturedAtUs - Self.movingFor }
        }
    }

    /// The screen now, to compare later frames with. `nil` before any frame.
    public func mark() -> Mark? {
        lock.withLock {
            seen.last.map { Mark(grid: $0.grid) }
        }
    }

    /// Whether the newest frame differs from `mark` somewhere that is not moving by itself.
    public func changed(since mark: Mark) -> Bool {
        lock.withLock {
            guard let now = seen.last?.grid, now.count == mark.grid.count else { return false }
            var turns = [Int](repeating: 0, count: now.count)
            for (earlier, later) in zip(seen, seen.dropFirst()) {
                for cell in turns.indices where abs(earlier.grid[cell] - later.grid[cell]) > Self.tolerance {
                    turns[cell] += 1
                }
            }
            return now.indices.contains { turns[$0] < 2 && abs(now[$0] - mark.grid[$0]) > Self.tolerance }
        }
    }

    /// A frame as a grid of mean brightness, from every fourth pixel each way.
    static func grid(_ frame: Frame) -> [Float] {
        var sums = [Float](repeating: 0, count: side * side)
        var counts = [Float](repeating: 0, count: side * side)
        frame.pixels.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
            for y in stride(from: 0, to: frame.height, by: 4) {
                let row = y * side / frame.height * side
                for x in stride(from: 0, to: frame.width, by: 4) {
                    let at = (y * frame.width + x) * 4
                    let cell = row + x * side / frame.width
                    sums[cell] += (Float(bytes[at]) + Float(bytes[at + 1]) + Float(bytes[at + 2])) / 3
                    counts[cell] += 1
                }
            }
        }
        return zip(sums, counts).map { $1 > 0 ? $0 / $1 : 0 }
    }
}
