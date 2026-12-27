import AppKit

// BlueDiver for macOS. With no arguments it is the app; `--rehearse` runs one
// task on a desktop in memory, for checking the loop without any permission.
// `--permissions` prints what macOS allows this app, for the app's own setup.
// `--reopen <pid>` starts the app again after macOS reopened it without its settings.
// `--task <text>` opens the app and sends that instruction once it is ready.
let arguments = Array(CommandLine.arguments.dropFirst())
if arguments.first == "--rehearse" {
    Task { @MainActor in exit(await rehearse(Array(arguments.dropFirst()))) }
    RunLoop.main.run()
} else if arguments.first == "--permissions" {
    MainActor.assumeIsolated {
        if MacComputer.canControl { print(Permission.control.service) }
        if MacComputer.canSeeScreen { print(Permission.screen.service) }
    }
} else if arguments.first == "--reopen", arguments.count > 1, let old = pid_t(arguments[1]) {
    Relaunch.replace(old, arguments: Array(arguments.dropFirst(2)))
} else {
    MainActor.assumeIsolated {
        let app = NSApplication.shared
        let flag = arguments.firstIndex(of: "--task")
        let task = flag.flatMap { arguments.indices.contains($0 + 1) ? arguments[$0 + 1] : nil }
        let delegate = AppDelegate(local: arguments.contains("--local"), task: task)
        app.delegate = delegate
        app.setActivationPolicy(.accessory)
        app.run()
    }
}
