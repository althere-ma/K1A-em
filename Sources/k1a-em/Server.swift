// Minimal HTTP server for local clients on 127.0.0.1.
import Foundation

struct Limits {
    static let maxBody = 4 << 20
    static let maxTexts = 32
    static let maxConcurrent = 2
}

final class Counter {
    private var n = 0
    private let lock = NSLock()
    func tryEnter(max: Int) -> Bool { lock.lock(); defer { lock.unlock() }; if n >= max { return false }; n += 1; return true }
    func leave() { lock.lock(); n -= 1; lock.unlock() }
}

func log(_ s: String) {
    let t = ISO8601DateFormatter().string(from: Date())
    FileHandle.standardError.write(("\(t) \(s)\n").data(using: .utf8)!)
}

final class Server {
    let port: UInt16
    let modelName: String
    let tokenizer: QwenTokenizer
    let embedder: Embedder
    let active = Counter()

    init(port: UInt16, modelName: String, tokenizer: QwenTokenizer, embedder: Embedder) {
        self.port = port; self.modelName = modelName; self.tokenizer = tokenizer; self.embedder = embedder
    }

    func run() -> Never {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { log("error: could not open socket"); exit(1) }
        var yes: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        let ok = withUnsafePointer(to: &addr) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) } }
        guard ok == 0, listen(fd, 16) == 0 else { log("error: no listener on 127.0.0.1:\(port); port may be in use"); exit(1) }
        log("listening on 127.0.0.1:\(port), model \(modelName), max tokens \(embedder.maxTokens)")
        while true {
            let c = accept(fd, nil, nil)
            if c < 0 { continue }
            Thread.detachNewThread { [self] in handle(c) }
        }
    }

    private func readRequest(_ c: Int32) -> (String, String, Data)? {
        var buf = Data()
        var chunk = [UInt8](repeating: 0, count: 65536)
        var headerEnd: Range<Data.Index>?
        while headerEnd == nil {
            let n = read(c, &chunk, chunk.count)
            if n <= 0 { return nil }
            buf.append(contentsOf: chunk[0..<n])
            headerEnd = buf.range(of: Data("\r\n\r\n".utf8))
            if headerEnd == nil && buf.count > 65536 { return nil }
        }
        let head = String(decoding: buf[..<headerEnd!.lowerBound], as: UTF8.self)
        let lines = head.components(separatedBy: "\r\n")
        let parts = lines.first?.split(separator: " ") ?? []
        guard parts.count >= 2 else { return nil }
        var length = 0
        for l in lines.dropFirst() {
            let kv = l.split(separator: ":", maxSplits: 1)
            if kv.count == 2, kv[0].trimmingCharacters(in: .whitespaces).lowercased() == "content-length" {
                length = Int(kv[1].trimmingCharacters(in: .whitespaces)) ?? -1
            }
        }
        if length < 0 || length > Limits.maxBody {
            // Drain a bounded amount so the client can receive a JSON error.
            var left = min(max(length, 0), 64 << 20) - (buf.count - headerEnd!.upperBound)
            while left > 0 { let n = read(c, &chunk, min(chunk.count, left)); if n <= 0 { break }; left -= n }
            return (String(parts[0]), String(parts[1]), Data([0xFF]))   // sentinel for invalid body length
        }
        var body = buf[headerEnd!.upperBound...]
        while body.count < length {
            let n = read(c, &chunk, min(chunk.count, length - body.count))
            if n <= 0 { return nil }
            body.append(contentsOf: chunk[0..<n])
        }
        return (String(parts[0]), String(parts[1]), Data(body.prefix(length)))
    }

    private func send(_ c: Int32, _ code: Int, _ obj: Any) {
        let body = (try? JSONSerialization.data(withJSONObject: obj)) ?? Data("{}".utf8)
        let reason = [200: "OK", 400: "Bad Request", 404: "Not Found", 405: "Method Not Allowed", 413: "Payload Too Large",
                      500: "Internal Server Error", 503: "Service Unavailable"][code] ?? "Error"
        var out = Data("HTTP/1.1 \(code) \(reason)\r\nContent-Type: application/json\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n".utf8)
        out.append(body)
        out.withUnsafeBytes { p in var off = 0; while off < p.count { let n = write(c, p.baseAddress! + off, p.count - off); if n <= 0 { break }; off += n } }
    }

    private func handle(_ c: Int32) {
        defer { close(c) }
        let t0 = DispatchTime.now()
        guard let (method, path, body) = readRequest(c) else { return }
        func done(_ code: Int, _ obj: Any, texts: Int = 0, tokens: Int = 0) {
            send(c, code, obj)
            let ms = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
            let endpoint = path == "/health" || path == "/api/embed" ? path : "unknown"
            log("\(endpoint) \(code) texts=\(texts) tokens=\(tokens) ms=\(String(format: "%.1f", ms))")
        }
        if body == Data([0xFF]) { return done(400, ["error": "invalid body length; maximum is \(Limits.maxBody) bytes"]) }
        if method == "GET" && path == "/health" { return done(200, ["status": "ok", "model": modelName]) }
        guard path == "/api/embed" else { return done(404, ["error": "unknown endpoint"]) }
        guard method == "POST" else { return done(405, ["error": "POST required"]) }
        guard let obj = try? JSONSerialization.jsonObject(with: body) as? [String: Any] else {
            return done(400, ["error": "body must be a JSON object"])
        }
        guard let model = obj["model"] as? String else { return done(400, ["error": "model is required"]) }
        guard model == modelName else { return done(404, ["error": "unknown model"]) }
        var texts: [String]
        if let s = obj["input"] as? String { texts = [s] }
        else if let a = obj["input"] as? [Any], a.allSatisfy({ $0 is String }) { texts = a as! [String] }
        else { return done(400, ["error": "input must be a string or an array of strings"]) }
        if texts.isEmpty || texts.contains(where: { $0.isEmpty }) { return done(400, ["error": "input must not be empty"]) }
        if texts.count > Limits.maxTexts { return done(400, ["error": "maximum is \(Limits.maxTexts) texts"], texts: texts.count) }
        guard active.tryEnter(max: Limits.maxConcurrent) else { return done(503, ["error": "server busy"], texts: texts.count) }
        defer { active.leave() }
        let ids = texts.map { tokenizer.encode($0, maxTokens: embedder.maxTokens) }
        let tokens = ids.reduce(0) { $0 + $1.count }
        let sem = DispatchSemaphore(value: 0)
        var result: Result<[[Float]], Error> = .success([])
        let emb = embedder
        Task.detached {
            do { var vs: [[Float]] = []; for t in ids { vs.append(try await emb.embed(ids: t)) }; result = .success(vs) }
            catch { result = .failure(error) }
            sem.signal()
        }
        sem.wait()
        switch result {
        case .success(let vs):
            let ns = Int(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds)
            done(200, ["model": modelName, "embeddings": vs.map { $0.map { Double($0) } },
                       "total_duration": ns, "load_duration": 0, "prompt_eval_count": tokens],
                 texts: texts.count, tokens: tokens)
        case .failure(let e):
            // Keep request contents out of the error response.
            done(500, ["error": "inference failed: \(type(of: e))"], texts: texts.count, tokens: tokens)
        }
    }
}
