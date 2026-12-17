// The exported graph consumes channels-first FP16 input with a fixed token bucket.
// h is [1, 1024, 1, L], mask is [1, L, 1, L], and cos/sin are [1, 128, 1, L].
import Foundation

enum AneInputs {
    static let dim = 1024, headDim = 128, theta = 1_000_000.0

    /// Memory-mapped little-endian FP16 table, with dimensions from embed.json.
    final class EmbedTable {
        let data: Data
        let rows: Int
        init(path: String) throws {
            let meta = (path as NSString).deletingPathExtension + ".json"
            guard let m = FileManager.default.contents(atPath: meta),
                  let j = try JSONSerialization.jsonObject(with: m) as? [String: Any],
                  let rows = j["rows"] as? Int, (j["dim"] as? Int) == AneInputs.dim,
                  (j["dtype"] as? String) == "float16", rows > 0,
                  rows <= Int.max / (AneInputs.dim * 2) else {
                throw EmbedError.badOutput("invalid embed.json: \(meta)")
            }
            data = try Data(contentsOf: URL(fileURLWithPath: path), options: .alwaysMapped)
            guard data.count == rows * AneInputs.dim * 2 else {
                throw EmbedError.badOutput("embed.f16: got \(data.count) bytes, expected \(rows * AneInputs.dim * 2)")
            }
            self.rows = rows
        }
        func row(_ id: Int32, into out: inout [Float16], column t: Int, stride L: Int) {
            let base = Int(id) * AneInputs.dim * 2
            data.withUnsafeBytes { raw in
                let p = raw.baseAddress!.advanced(by: base).assumingMemoryBound(to: Float16.self)
                for c in 0..<AneInputs.dim { out[c * L + t] = p[c] }
            }
        }
    }

    static func h(_ ids: [Int32], L: Int, table: EmbedTable) -> [Float16] {
        var out = [Float16](repeating: 0, count: dim * L)
        for (t, id) in ids.prefix(L).enumerated() where Int(id) < table.rows && id >= 0 {
            table.row(id, into: &out, column: t, stride: L)
        }
        return out
    }

    static func mask(n: Int, L: Int) -> [Float16] {
        var out = [Float16](repeating: -10000, count: L * L)
        for k in 0..<min(n, L) { for q in k..<L { out[k * L + q] = 0 } }
        return out
    }

    static func rope(L: Int) -> (cos: [Float16], sin: [Float16]) {
        var c = [Float16](repeating: 0, count: headDim * L), s = c
        for i in 0..<(headDim / 2) {
            let inv = 1.0 / pow(theta, Double(2 * i) / Double(headDim))
            for t in 0..<L {
                let a = Double(t) * inv
                let cv = Float16(Foundation.cos(a)), sv = Float16(Foundation.sin(a))
                c[i * L + t] = cv; c[(i + headDim / 2) * L + t] = cv
                s[i * L + t] = sv; s[(i + headDim / 2) * L + t] = sv
            }
        }
        return (c, s)
    }
}
