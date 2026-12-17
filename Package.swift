// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "K1A-em",
    platforms: [.macOS("27.0")],
    products: [.executable(name: "k1a-em", targets: ["k1a-em"])],
    targets: [
        .executableTarget(name: "k1a-em", swiftSettings: [.swiftLanguageMode(.v5)])
    ]
)
