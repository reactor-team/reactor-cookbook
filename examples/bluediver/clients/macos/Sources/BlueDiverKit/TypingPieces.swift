/// One keyboard event's worth of a text to type.
public enum TypingPiece: Equatable, Sendable {
    /// UTF-16 units to type as they are, whatever the keyboard layout.
    case text([UInt16])
    case enter
    case tab

    /// The most UTF-16 units macOS delivers in one keyboard event.
    static let limit = 20

    /// Split a text into the events that type it. Characters stay whole, and
    /// line breaks and tabs are key presses, which text fields expect.
    public static func pieces(of text: String) -> [TypingPiece] {
        var pieces: [TypingPiece] = []
        var units: [UInt16] = []
        func flush() {
            if !units.isEmpty { pieces.append(.text(units)) }
            units = []
        }
        for character in text {
            switch character {
            case "\n", "\r", "\r\n":
                flush()
                pieces.append(.enter)
            case "\t":
                flush()
                pieces.append(.tab)
            default:
                let next = Array(String(character).utf16)
                if units.count + next.count > limit { flush() }
                units += next
            }
        }
        flush()
        return pieces
    }
}
