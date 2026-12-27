// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "BlueDiver",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "BlueDiverKit", targets: ["BlueDiverKit"]),
        .executable(name: "BlueDiver", targets: ["BlueDiver"]),
    ],
    dependencies: [
        .package(url: "https://github.com/reactor-team/reactor-client-sdks", from: "1.8.0")
    ],
    targets: [
        // The loop, the confirmation rules and a desktop in memory. No Reactor,
        // no AppKit: what the tests cover.
        .target(name: "BlueDiverKit", swiftSettings: [.swiftLanguageMode(.v5)]),
        // The app: the Reactor session, the real screen, pointer and keyboard, and the panel.
        .executableTarget(
            name: "BlueDiver",
            dependencies: ["BlueDiverKit", .product(name: "Reactor", package: "reactor-client-sdks")],
            swiftSettings: [.swiftLanguageMode(.v5)],
            // The SDK's library holds Objective-C categories, which the linker
            // drops without this. The app then builds, and crashes on connect.
            linkerSettings: [.unsafeFlags(["-Xlinker", "-ObjC"])]
        ),
        .testTarget(
            name: "ConnectionTests",
            dependencies: ["BlueDiver", .product(name: "Reactor", package: "reactor-client-sdks")],
            swiftSettings: [.swiftLanguageMode(.v5)]),
        .testTarget(name: "BlueDiverKitTests", dependencies: ["BlueDiverKit"], swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)
