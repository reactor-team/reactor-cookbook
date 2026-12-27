import Foundation

/// A source of speech: mono 16-bit samples at 16 kHz.
public protocol Microphone: AnyObject {
    /// Start delivering what is heard, a short block at a time.
    func start(deliver: @escaping @Sendable ([Int16]) -> Void) throws
    func stop()
}

/// Notices that the user has started to speak, before anyone knows what they say.
///
/// Speech is sound at least `level` loud, as RMS of full scale, for `onset`
/// seconds. It is over when its words arrive, or `wordsWithin` seconds after
/// the last sound when none do: the noise had no words in it.
public final class SpeechOnset: @unchecked Sendable {
    public static let sampleRate = 16_000
    let level = 0.01
    let onset = 0.12
    let gap = 0.25
    let wordsWithin: Double

    private let lock = NSLock()
    private let now: @Sendable () -> Double
    private var loudFor = 0.0
    private var loudAt = -Double.infinity
    private var began = false

    public init(wordsWithin: Double = 3.0, now: @escaping @Sendable () -> Double = { ProcessInfo.processInfo.systemUptime }) {
        self.wordsWithin = wordsWithin
        self.now = now
    }

    /// Take the next samples from the microphone; return whether they began speech.
    public func feed(_ samples: [Int16]) -> Bool {
        guard !samples.isEmpty else { return false }
        let power = samples.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(samples.count)
        let loud = power.squareRoot() / 32768 >= level
        return lock.withLock {
            let time = now()
            guard loud else {
                if time - loudAt > gap { loudFor = 0 }
                return false
            }
            loudFor += Double(samples.count) / Double(Self.sampleRate)
            let wasSpeaking = began && time - loudAt < wordsWithin
            loudAt = time
            if wasSpeaking || loudFor < onset { return false }
            began = true
            return true
        }
    }

    /// Whether speech has begun and its words have not arrived yet.
    public var speaking: Bool { lock.withLock { began && now() - loudAt < wordsWithin } }

    /// The words have arrived.
    public func settled() {
        lock.withLock {
            began = false
            loudFor = 0
        }
    }
}
