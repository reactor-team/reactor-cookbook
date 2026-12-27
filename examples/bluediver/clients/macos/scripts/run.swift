// Launch the bundle through macOS so it uses the app's privacy permissions.
// Keep the key out of the command line and the built app.
import AppKit

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

let built = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .deletingLastPathComponent().appendingPathComponent("build/BlueDiver.app")
// With --installed, the copy that scripts/build.sh --install put in /Applications.
let bundle = CommandLine.arguments.contains("--installed") ? URL(fileURLWithPath: "/Applications/BlueDiver.app") : built
guard let app = Bundle(url: bundle), let identifier = app.bundleIdentifier else {
    fail("Build BlueDiver first with scripts/build.sh, adding --install for the copy in /Applications.")
}
let environment = ProcessInfo.processInfo.environment
let models = environment.filter { ["BLUEDIVER_MODELS", "BLUEDIVER_MODEL"].contains($0.key) && !$0.value.isEmpty }
guard !models.isEmpty else {
    fail("Set BLUEDIVER_MODELS to the deployments, such as flashcua=your-org/bluediver-flashcua, or BLUEDIVER_MODEL to one.")
}
guard models.values.allSatisfy({ $0.contains("/") }) else {
    fail("Name each deployment in full, such as your-org/bluediver-flashcua.")
}
guard let key = environment["REACTOR_API_KEY"], !key.isEmpty else {
    fail("Set REACTOR_API_KEY to a key with access to the deployment.")
}
guard NSRunningApplication.runningApplications(withBundleIdentifier: identifier).isEmpty else {
    fail("Quit BlueDiver from the menu bar before relaunching with new settings.")
}
let configuration = NSWorkspace.OpenConfiguration()
// With --task "…", send that instruction as soon as the app is ready.
if let flag = CommandLine.arguments.firstIndex(of: "--task") {
    guard CommandLine.arguments.indices.contains(flag + 1) else { fail("Put the task in quotes after --task.") }
    configuration.arguments = ["--task", CommandLine.arguments[flag + 1]]
}
configuration.environment = models.merging(["REACTOR_API_KEY": key]) { $1 }
NSWorkspace.shared.openApplication(at: bundle, configuration: configuration) { running, error in
    guard running != nil else { fail(error?.localizedDescription ?? "Could not launch BlueDiver.") }
    exit(0)
}
RunLoop.main.run()
