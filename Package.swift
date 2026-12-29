// swift-tools-version:6.4

import PackageDescription

// CMake builds and probes the C library, as for every other binding, and SwiftPM links the artifact
// bundle it produced. A checkout points `NUMKONG_SWIFT_ARTIFACT` at the one
// `cmake --build --preset swift` wrote, relative to this directory; everyone else downloads the
// release's, whose checksum the release workflow writes.
let release = "https://github.com/ashvardanian/NumKong/releases/download/v8.0.0-rc.1"
let checksum = "0000000000000000000000000000000000000000000000000000000000000000"

let library: Target =
    if let artifact = Context.environment["NUMKONG_SWIFT_ARTIFACT"] {
        .binaryTarget(name: "NumKongC", path: artifact)
    } else {
        .binaryTarget(name: "NumKongC", url: "\(release)/NumKongC.artifactbundle.zip", checksum: checksum)
    }

let package = Package(
    name: "NumKong",
    platforms: [
        .macOS(.v26),
        .iOS(.v26),
        .tvOS(.v26),
        .watchOS(.v26),
        .visionOS(.v26),
    ],
    products: [
        .library(name: "NumKong", targets: ["NumKong"])
    ],
    targets: [
        library,
        .target(
            name: "NumKong",
            dependencies: ["NumKongC"],
            path: "swift",
            exclude: ["README.md"]
        ),
        .testTarget(
            name: "Test",
            dependencies: ["NumKong"],
            path: "test/swift"
        ),
        .testTarget(
            name: "Bench",
            dependencies: ["NumKong"],
            path: "bench/swift"
        ),
    ]
)
