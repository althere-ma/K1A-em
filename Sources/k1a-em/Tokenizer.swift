// Qwen byte-level BPE from the checkpoint tokenizer.json.
import Foundation

enum TokenizerError: Error, CustomStringConvertible {
    case unreadable(String)
    var description: String { switch self { case .unreadable(let m): return "could not read tokenizer: \(m)" } }
}

final class QwenTokenizer {
    let vocab: [String: Int32]
    let ranks: [String: Int]          // key: left + "\u{1}" + right
    let added: [(String, Int32)]      // added tokens, longest first
    let eosId: Int32
    let splitter: NSRegularExpression
    private let byteChar: [Character]
    private var cache: [String: [Int32]] = [:]
    private let lock = NSLock()

    static let pattern = #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#

    init(path: String, eosToken: String = "<|endoftext|>") throws {
        guard let data = FileManager.default.contents(atPath: path),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let v = model["vocab"] as? [String: Any],
              let m = model["merges"] as? [Any] else { throw TokenizerError.unreadable(path) }
        var vocab: [String: Int32] = [:]
        vocab.reserveCapacity(v.count)
        for (k, x) in v { if let n = x as? NSNumber { vocab[k] = n.int32Value } }
        var ranks: [String: Int] = [:]
        ranks.reserveCapacity(m.count)
        for (i, e) in m.enumerated() {
            if let pair = e as? [String], pair.count == 2 { ranks[pair[0] + "\u{1}" + pair[1]] = i }
            else if let s = e as? String, let sp = s.firstIndex(of: " ") {
                ranks[String(s[..<sp]) + "\u{1}" + String(s[s.index(after: sp)...])] = i
            } else { throw TokenizerError.unreadable("merge \(i)") }
        }
        var added: [(String, Int32)] = []
        for a in (root["added_tokens"] as? [[String: Any]]) ?? [] {
            if let c = a["content"] as? String, let id = (a["id"] as? NSNumber)?.int32Value { added.append((c, id)) }
        }
        added.sort { $0.0.count > $1.0.count }
        guard let eos = added.first(where: { $0.0 == eosToken })?.1 ?? vocab[eosToken] else {
            throw TokenizerError.unreadable("missing \(eosToken)")
        }
        self.vocab = vocab; self.ranks = ranks; self.added = added; self.eosId = eos
        self.splitter = try NSRegularExpression(pattern: QwenTokenizer.pattern)
        self.byteChar = QwenTokenizer.bytesToUnicode()
    }

    /// Map each byte to a printable Unicode character, following GPT-2.
    static func bytesToUnicode() -> [Character] {
        var bs: [Int] = Array(33...126) + Array(161...172) + Array(174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) { bs.append(b); cs.append(256 + n); n += 1 }
        var table = [Character](repeating: " ", count: 256)
        for (b, c) in zip(bs, cs) { table[b] = Character(Unicode.Scalar(UInt32(c))!) }
        return table
    }

    /// Token IDs with the final EOS included in the length limit.
    func encode(_ text: String, maxTokens: Int) -> [Int32] {
        var out: [Int32] = []
        let nfc = text.precomposedStringWithCanonicalMapping
        for (piece, special) in splitAdded(nfc) {
            if let id = special { out.append(id); continue }
            let ns = piece as NSString
            var pos = 0   // Isolated splitting retains text between matches
            for m in splitter.matches(in: piece, range: NSRange(location: 0, length: ns.length)) {
                if m.range.location > pos {
                    out.append(contentsOf: bpe(word: ns.substring(with: NSRange(location: pos, length: m.range.location - pos))))
                }
                out.append(contentsOf: bpe(word: ns.substring(with: m.range)))
                pos = m.range.location + m.range.length
            }
            if pos < ns.length { out.append(contentsOf: bpe(word: ns.substring(from: pos))) }
        }
        if out.count > maxTokens - 1 { out.removeSubrange((maxTokens - 1)...) }
        out.append(eosId)
        return out
    }

    /// Split at literal added tokens, trying the longest matches first.
    func splitAdded(_ s: String) -> [(String, Int32?)] {
        var parts: [(String, Int32?)] = []
        var rest = Substring(s)
        var buf = ""
        outer: while !rest.isEmpty {
            if rest.first == "<" {
                for (tok, id) in added where rest.hasPrefix(tok) {
                    if !buf.isEmpty { parts.append((buf, nil)); buf = "" }
                    parts.append((tok, id)); rest = rest.dropFirst(tok.count); continue outer
                }
            }
            buf.append(rest.removeFirst())
        }
        if !buf.isEmpty { parts.append((buf, nil)) }
        return parts
    }

    func bpe(word: String) -> [Int32] {
        lock.lock(); if let c = cache[word] { lock.unlock(); return c }; lock.unlock()
        var symbols: [String] = word.utf8.map { String(byteChar[Int($0)]) }
        while symbols.count > 1 {
            var best = Int.max, at = -1
            for i in 0..<(symbols.count - 1) {
                if let r = ranks[symbols[i] + "\u{1}" + symbols[i + 1]], r < best { best = r; at = i }
            }
            if at < 0 { break }
            let a = symbols[at], b = symbols[at + 1]
            var merged: [String] = []
            merged.reserveCapacity(symbols.count)
            var i = 0
            while i < symbols.count {
                if i < symbols.count - 1 && symbols[i] == a && symbols[i + 1] == b { merged.append(a + b); i += 2 }
                else { merged.append(symbols[i]); i += 1 }
            }
            symbols = merged
        }
        // Fall back to the byte vocabulary if a merged token is missing.
        var ids: [Int32] = []
        for s in symbols {
            if let id = vocab[s] { ids.append(id) }
            else { for ch in s { if let id = vocab[String(ch)] { ids.append(id) } } }
        }
        lock.lock(); if cache.count < 200_000 { cache[word] = ids }; lock.unlock()
        return ids
    }
}
