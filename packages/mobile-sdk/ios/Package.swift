// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "VeroIDSDK",
    platforms: [.iOS(.v15)],
    products: [
        .library(name: "VeroIDSDK", targets: ["VeroIDSDK"]),
    ],
    targets: [
        .target(
            name: "VeroIDSDK",
            path: "Sources/VeroIDSDK"
        ),
    ]
)
