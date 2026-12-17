import Foundation
import CoreAI

protocol Embedder: AnyObject {
    var dimension: Int { get }
    var maxTokens: Int { get }
    func embed(ids: [Int32]) async throws -> [Float]
}

enum EmbedError: Error, CustomStringConvertible {
    case noFunctions, tooLong(Int), badOutput(String)
    var description: String {
        switch self {
        case .noFunctions: return "model has no embed_L<length> functions"
        case .tooLong(let n): return "no input bucket fits \(n) tokens"
        case .badOutput(let m): return "invalid model output: \(m)"
        }
    }
}

func l2normalize(_ v: inout [Float]) throws {
    var s: Float = 0
    for x in v { s += x * x }
    let n = s.squareRoot()
    guard n.isFinite, n > 0 else { throw EmbedError.badOutput("invalid vector norm") }
    for i in v.indices { v[i] /= n }
}

/// Parse the token bucket from a Core AI function name, such as embed_L128.
func bucketLength(functionName name: String) -> Int? {
    guard name.hasPrefix("embed_") else { return nil }
    var rest = name.dropFirst("embed_".count)
    if rest.first == "L" { rest = rest.dropFirst() }
    guard let L = Int(rest), L > 0 else { return nil }
    return L
}

/// Serialize calls into the same model instance.
actor AsyncGate {
    private var busy = false
    private var waiters: [CheckedContinuation<Void, Never>] = []
    func enter() async {
        if !busy { busy = true; return }
        await withCheckedContinuation { waiters.append($0) }
    }
    func leave() {
        if waiters.isEmpty { busy = false } else { waiters.removeFirst().resume() }
    }
}

/// Prepare input tensors on the host and pool the final real token from the exported graph.
final class AneLayoutEmbedder: Embedder {
    let dimension = AneInputs.dim
    let model: AIModel
    let functions: [Int: InferenceFunction]
    let buckets: [Int]
    let table: AneInputs.EmbedTable
    var maxTokens: Int { buckets.last ?? 0 }
    private let gate = AsyncGate()

    init(url: URL, embedPath: String, preferCPU: Bool) async throws {
        table = try AneInputs.EmbedTable(path: embedPath)
        let options = preferCPU ? SpecializationOptions.cpuOnly
                                : SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        model = try await AIModel(contentsOf: url, options: options)
        var fns: [Int: InferenceFunction] = [:]
        for name in model.functionNames {
            if let L = bucketLength(functionName: name), let f = try model.loadFunction(named: name) { fns[L] = f }
        }
        guard !fns.isEmpty else { throw EmbedError.noFunctions }
        functions = fns
        buckets = fns.keys.sorted()
    }

    func embed(ids: [Int32]) async throws -> [Float] {
        guard let L = buckets.first(where: { $0 >= ids.count }), let fn = functions[L] else {
            throw EmbedError.tooLong(ids.count)
        }
        let n = ids.count
        let r = AneInputs.rope(L: L)
        let inputs: [String: NDArray] = [
            "h": NDArray(scalars: AneInputs.h(ids, L: L, table: table), shape: [1, AneInputs.dim, 1, L]),
            "mask": NDArray(scalars: AneInputs.mask(n: n, L: L), shape: [1, L, 1, L]),
            "cos": NDArray(scalars: r.cos, shape: [1, AneInputs.headDim, 1, L]),
            "sin": NDArray(scalars: r.sin, shape: [1, AneInputs.headDim, 1, L]),
        ]
        await gate.enter()
        var outputs: InferenceFunction.Outputs
        do { outputs = try await fn.run(inputs: inputs) } catch { await gate.leave(); throw error }
        await gate.leave()
        guard let value = outputs.remove("hidden"), let nd = value.ndArray else { throw EmbedError.badOutput("missing hidden tensor") }
        guard nd.shape == [1, dimension, 1, L], nd.strides.count == 4 else { throw EmbedError.badOutput("unexpected shape \(nd.shape)") }
        let sc = nd.strides[1], st = nd.strides[3]
        var v = [Float](repeating: 0, count: dimension)
        switch nd.scalarType {
        case .float16:
            nd.view(as: Float16.self).withUnsafePointer { p, _, _ in for c in 0..<dimension { v[c] = Float(p[c * sc + (n - 1) * st]) } }
        case .float32:
            nd.view(as: Float.self).withUnsafePointer { p, _, _ in for c in 0..<dimension { v[c] = p[c * sc + (n - 1) * st] } }
        default:
            throw EmbedError.badOutput("unexpected type \(nd.scalarType)")
        }
        try l2normalize(&v)
        return v
    }
}
