import CoreAI
import Foundation

let usage = """
Usage:
  k1a-em --model PATH --embed PATH --tokenizer PATH [--port 8080] [--name NAME] [--prefer ne|cpu]
  k1a-em --probe

Serve K1A text embeddings over HTTP on 127.0.0.1.
"""

func fail(_ message: String) -> Never {
    log("error: \(message)")
    exit(2)
}

let arguments = Array(CommandLine.arguments.dropFirst())
if arguments.isEmpty || arguments == ["--help"] || arguments == ["-h"] {
    print(usage)
    exit(0)
}
if arguments == ["--probe"] {
    print("Device: \(AIModel.deviceArchitectureName)")
    print("Available compute units: \(ComputeUnitKind.availableKinds.map { "\($0)" }.sorted())")
    exit(0)
}

let knownOptions: Set<String> = ["--model", "--embed", "--tokenizer", "--port", "--name", "--prefer"]
var options: [String: String] = [:]
var index = 0
while index < arguments.count {
    let key = arguments[index]
    guard knownOptions.contains(key) else { fail("unknown option \(key)") }
    guard options[key] == nil else { fail("duplicate option \(key)") }
    guard index + 1 < arguments.count, !arguments[index + 1].hasPrefix("--") else {
        fail("missing value for \(key)")
    }
    options[key] = arguments[index + 1]
    index += 2
}

guard let modelPath = options["--model"], let embedPath = options["--embed"],
      let tokenizerPath = options["--tokenizer"] else {
    fail("--model, --embed and --tokenizer are required")
}
guard let port = UInt16(options["--port"] ?? "8080"), port != 0 else {
    fail("--port must be an integer from 1 to 65535")
}
let preference = options["--prefer"] ?? "ne"
guard preference == "ne" || preference == "cpu" else { fail("--prefer expects ne or cpu") }
let name = options["--name"] ?? "qwen3-embedding:0.6b-k1a"

do {
    let tokenizer = try QwenTokenizer(path: tokenizerPath)
    let embedder = try await AneLayoutEmbedder(
        url: URL(fileURLWithPath: modelPath), embedPath: embedPath, preferCPU: preference == "cpu"
    )
    Server(port: port, modelName: name, tokenizer: tokenizer, embedder: embedder).run()
} catch {
    fail(error.localizedDescription)
}
