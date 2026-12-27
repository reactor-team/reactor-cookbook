import AppKit

/// The logo in the menu bar, as tall as a capital letter of the name beside it
/// and standing on the same line.
enum MenuBarLogo {
    /// The drawing's own proportions, from the view box of `BlueDiverMenu.svg`.
    private static let aspect: CGFloat = 236 / 167

    static func image(_ logo: NSImage, beside font: NSFont) -> NSImage {
        let height = (font.capHeight * 2).rounded() / 2
        let width = (height * aspect * 2).rounded() / 2
        // The button centers the image, and centers the name one point higher.
        // `below` is how far under the middle the name stands, in whole points
        // so that the logo's edges stay sharp.
        let below = ((font.ascender + font.descender) / 2 - 1).rounded()
        let half = max(below, height - below).rounded(.up)
        let size = NSSize(width: width, height: 2 * half)
        // The drawing is wider than tall inside a square canvas of its own.
        let source = NSRect(x: 0, y: logo.size.height * (1 - 1 / aspect) / 2, width: logo.size.width, height: logo.size.height / aspect)
        let image = NSImage(size: size, flipped: false) { _ in
            logo.draw(in: NSRect(x: 0, y: half - below, width: width, height: height), from: source, operation: .sourceOver, fraction: 1)
            return true
        }
        image.isTemplate = true
        image.accessibilityDescription = "BlueDiver"
        return image
    }
}
