import AVFoundation
import BlueDiverKit

/// The default input device, as mono 16-bit samples at 16 kHz.
final class MacMicrophone: Microphone {
    private let engine = AVAudioEngine()

    static var allowed: Bool { AVCaptureDevice.authorizationStatus(for: .audio) == .authorized }

    func start(deliver: @escaping @Sendable ([Int16]) -> Void) throws {
        let input = engine.inputNode
        let heard = input.outputFormat(forBus: 0)
        let rate = Double(SpeechOnset.sampleRate)
        guard heard.sampleRate > 0,
            let wanted = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: rate, channels: 1, interleaved: true),
            let converter = AVAudioConverter(from: heard, to: wanted)
        else { throw ClientError(description: "The microphone cannot be read.") }
        input.installTap(onBus: 0, bufferSize: 1024, format: heard) { buffer, _ in
            let room = AVAudioFrameCount(Double(buffer.frameLength) * rate / heard.sampleRate) + 16
            guard let converted = AVAudioPCMBuffer(pcmFormat: wanted, frameCapacity: room) else { return }
            var given = false
            var failure: NSError?
            converter.convert(to: converted, error: &failure) { _, status in
                status.pointee = given ? .noDataNow : .haveData
                defer { given = true }
                return given ? nil : buffer
            }
            guard failure == nil, converted.frameLength > 0, let samples = converted.int16ChannelData else { return }
            deliver(Array(UnsafeBufferPointer(start: samples[0], count: Int(converted.frameLength))))
        }
        try engine.start()
    }

    func stop() {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
    }
}
