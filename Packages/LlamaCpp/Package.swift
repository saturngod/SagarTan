// swift-tools-version: 5.9
// llama.cpp (official ggml-org release build) with libmtmd, used to run Raj 0.6B and 1.7B.
// To update: change the tag in the URL and run `swift package compute-checksum` on the new zip.
import PackageDescription

let package = Package(
    name: "LlamaCpp",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "LlamaCpp", targets: ["llama"]),
    ],
    targets: [
        .binaryTarget(
            name: "llama",
            url: "https://github.com/ggml-org/llama.cpp/releases/download/b13032/llama-b13032-xcframework.zip",
            checksum: "c42a9588bbcd2565f95d0f5c5c832f327396ffe40baa75e3316047d895bbb942"
        ),
    ]
)
