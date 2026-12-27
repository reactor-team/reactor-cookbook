import AppKit

/// Starting the app again with the settings it was given. The key stays in the
/// environment of these processes and is never written to disk.
enum Relaunch {
    static func open(arguments: [String], done: @escaping @Sendable (Bool) -> Void) {
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.createsNewApplicationInstance = true
        configuration.arguments = arguments
        configuration.environment = ProcessInfo.processInfo.environment.filter {
            $0.key.hasPrefix("REACTOR_") || $0.key.hasPrefix("BLUEDIVER_")
        }
        NSWorkspace.shared.openApplication(at: Bundle.main.bundleURL, configuration: configuration) { running, _ in
            done(running != nil)
        }
    }

    /// Start a second process that outlives this one and runs `replace`.
    static func leaveHelper() {
        guard let program = Bundle.main.executableURL else { return }
        let process = Process()
        process.executableURL = program
        process.arguments = ["--reopen", String(getpid())] + CommandLine.arguments.dropFirst()
        try? process.run()
    }

    /// Wait for macOS to reopen the app after process `old` quits, then swap that
    /// copy for one with the settings. After an ordinary quit none appears, and
    /// this gives up.
    static func replace(_ old: pid_t, arguments: [String]) {
        let bundle = Bundle.main.bundleIdentifier ?? ""
        let deadline = Date().addingTimeInterval(10)
        var reopened: NSRunningApplication?
        while reopened == nil, Date() < deadline {
            RunLoop.main.run(until: Date().addingTimeInterval(0.2))
            reopened = NSRunningApplication.runningApplications(withBundleIdentifier: bundle)
                .first { $0.processIdentifier != old && $0.processIdentifier != getpid() && $0.isFinishedLaunching }
        }
        guard let reopened else { exit(0) }
        reopened.terminate()
        while !reopened.isTerminated, Date() < deadline.addingTimeInterval(5) {
            RunLoop.main.run(until: Date().addingTimeInterval(0.1))
        }
        guard reopened.isTerminated else { exit(1) }
        open(arguments: arguments) { exit($0 ? 0 : 1) }
        RunLoop.main.run()
    }
}
