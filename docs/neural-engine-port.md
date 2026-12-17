# Porting Qwen3-Embedding to the Apple Neural Engine with K1A-em

K1A-em moves the transformer layers of Qwen3-Embedding-0.6B onto the Apple Neural Engine (ANE) through Core AI. On an M4 Pro, the original build sustained 37.6 requests per minute with 32 texts per request. Its embeddings reached a minimum cosine similarity of 0.9995 against the Hugging Face FP32 reference on 380 synthetic texts. Moving the work off the GPU helped separate the two workloads, although a saturated embedding stream still slowed GPU generation on the same Mac. [K1A-em repository](https://github.com/althere-ma/K1A-em).

## Adapting the transformer for Core AI

The port starts with the published 0.6B checkpoint and uses its learned weights without retraining. The model has 28 transformer layers with 16 query heads and eight key/value heads. To target the ANE, K1A-em applies the channels-first layout and head-wise attention formulation described in Apple's 2022 transformer work, then adapts them to Qwen3's grouped-query attention, rotary position encoding and normalization. [Pinned checkpoint configuration](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/config.json) · [Apple's ANE transformer reference](https://machinelearning.apple.com/research/neural-engine-transformers).

The compiler probes showed why graph structure matters. The individual matrix multiplications, softmax and mask addition compiled in isolation, but a conventional four-dimensional attention graph failed when those operations were combined. Slicing heads along the channel axis and expressing the two attention products with `einsum` gave Core AI a graph it could specialize for the ANE. The exported graph uses tensors laid out as `[batch, channels, 1, sequence]` and represents the learned linear projections as 1×1 convolutions. Each key/value head serves two query heads, and softmax runs along the key axis. [Converter implementation](https://github.com/althere-ma/K1A-em/blob/0bf3ff93a2f315f324ddb2310869eb847a603a33/scripts/convert_ane.py).

The Python converter exports the adapted PyTorch graph through `coreai-torch`. It saves a single FP16 `.aimodel` package with four fixed sequence shapes of 128, 256, 512 and 1,024 tokens. The Swift service chooses the smallest function that fits each input. A shorter input therefore avoids the cost of always running the largest shape. The release builds the assets from the pinned checkpoint locally. [Core AI Torch documentation](https://apple.github.io/coreai-torch/) · [Build instructions](https://github.com/althere-ma/K1A-em/blob/0bf3ff93a2f315f324ddb2310869eb847a603a33/README.md#run-on-a-mac).

### The work on each side of the graph

The Swift process normalizes Unicode to NFC, tokenizes the input and looks up the token vectors in a memory-mapped FP16 table. It supplies those vectors to the model along with the causal padding mask and sine and cosine tables for rotary position encoding. The transformer returns the hidden states for the whole sequence. Swift then takes the state at the last real token and L2-normalizes it to produce a 1,024-dimensional unit vector. The measured model package was about 891 MB, with another 311 MB for the token table. [Swift inference path](https://github.com/althere-ma/K1A-em/blob/0bf3ff93a2f315f324ddb2310869eb847a603a33/Sources/k1a-em/Embedder.swift) · [Reference measurements](https://github.com/althere-ma/K1A-em/blob/0bf3ff93a2f315f324ddb2310869eb847a603a33/README.md#reference-measurements).

One numerical change deserves attention. RMSNorm first divides each activation vector by its maximum absolute value, with a floor on the divisor, to keep the FP16 squares bounded. The implementation uses the same epsilon in the scaled domain, which changes the effective epsilon in the original coordinates. The result is a measured approximation to the checkpoint's RMSNorm. [RMSNorm implementation](https://github.com/althere-ma/K1A-em/blob/0bf3ff93a2f315f324ddb2310869eb847a603a33/scripts/convert_ane.py#L56).

## What the measurements show

### Fidelity and retrieval

The fidelity test used 380 synthetic inputs consisting of 300 English and Russian passages, 60 questions, and 20 edge cases. The original K1A service produced finite unit vectors on all inputs. Against the pinned checkpoint in Hugging Face Transformers at FP32, cosine similarity was **0.9995 minimum** and **0.9999 median**. These measurements characterize the conversion on this corpus. [Reference measurements](https://github.com/althere-ma/K1A-em/blob/0bf3ff93a2f315f324ddb2310869eb847a603a33/README.md#reference-measurements).

A separate comparison used the existing Ollama embedding backend. On the synthetic retrieval set, the top result agreed for all 60 questions, and both backends retrieved the target in the top five for 56 of 60. Individual vectors still differed. The lowest cosine against Ollama was 0.8723, and a follow-up traced the largest outlier to Unicode normalization of a decomposed string. Using a separate embedding model identifier and testing retrieval before mixing backends protects an existing index from that kind of drift.

### Latency and throughput

The December 2026 load tests ran on M4 and M4 Pro systems. The load generator bracketed K1A with runs of the existing Ollama service on the same Mac. The saturation phase offered up to 50 requests per minute, with 32 texts per request and two requests in flight. K1A processed the texts inside a request sequentially. The single-text probe ran during the ordinary workload, so its latency describes a different load from the 32-text rows.

| Measurement | M4 | M4 Pro |
| --- | ---: | ---: |
| Single-text request p95 | 61.5 ms | 81.4 ms |
| Sustained requests per minute, 32 texts each | 35.6 | 37.6 |
| 32-text request p95 at saturation | 3.70 s | 3.49 s |
| Embedding service GPU time during a separate load probe | 0.0 ms/s | 0.0 ms/s |

On the M4 Pro, the two Ollama single-text p95 measurements were about 63 ms and 507 ms. That spread makes a single speedup ratio misleading. The sustained request rate and batch p95 describe the capacity of this implementation under the specified load. [Published reference measurements](https://github.com/althere-ma/K1A-em/blob/0bf3ff93a2f315f324ddb2310869eb847a603a33/README.md#reference-measurements).

### Evidence of Neural Engine execution

The Swift service asks Core AI to prefer the ANE. Apple's specialization API can still place incompatible operations or groups of operations on other allowed compute units. In the load probes, kernel events associated an ANE program with the embedding process, and the reported ANE power rose from idle to about 5.8 W on the M4 and 5.9 W on the M4 Pro. Process telemetry reported 0.0 ms/s of GPU time during the same probes. Together these observations establish ANE activity and very low measured GPU use for the workload. Per-operation placement calls for a Core AI Instruments trace on the target Mac. [Core AI compute-unit preference](https://developer.apple.com/documentation/coreai/specializationoptions/preferredcomputeunitkind.md).

### Concurrent workloads

On the M4 Pro, a saturated K1A stream reduced Qwen4 generation throughput by about 11% in the alternating runs after warm-up. In a separate long-context run, Inkling generation fell about 10% at seven embedding requests per minute and about 21% at saturation. Two saturated encoder processes also shared the ANE. Each handled about 19.5 requests per minute when both ran, compared with about 37.1 requests per minute alone, and each saw its 32-text p95 rise from about 3.5 s to 6.8 s. The results show contention between concurrent workloads on the same system. The experiments did not isolate memory bandwidth and host CPU work as causes. [Published Qwen4 result](https://github.com/althere-ma/K1A-em/blob/0bf3ff93a2f315f324ddb2310869eb847a603a33/README.md#reference-measurements).

## Deployment limits and reproduction

- **Context length.** The upstream checkpoint supports 32,768 positions. K1A-em serves a maximum of 1,024 tokens including the end-of-text token. It truncates longer inputs, so document chunking is part of the retrieval configuration. [Checkpoint configuration](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/config.json) · [Service behavior](https://github.com/althere-ma/K1A-em/blob/0bf3ff93a2f315f324ddb2310869eb847a603a33/README.md#run-on-a-mac).

- **Startup.** First specialization took 329 seconds on the benchmark M4 Pro. A later smoke test of the public Swift service reached readiness in 351.7 seconds using the existing converted asset and returned two normalized vectors. These are cold-start measurements for those setups. The latency table describes the original loaded service.

- **Memory.** The on-disk package size and the Swift process's resident memory measure different things. Core AI also uses a shared service. Its resident footprint can include memory that was present before K1A-em started. Measure the change from idle and the system's memory pressure alongside process memory, especially on smaller Macs running a generator.

- **Coverage.** The tested graph uses FP16. The recorded fidelity results use synthetic data, and the benchmark covers two machines. Changes to precision, sequence lengths, hardware or OS need their own quality and performance measurements.

To try the port, use the repository's pinned checkpoint and dependency versions on an Apple silicon Mac with macOS 27 or later. The README walks through conversion, building the Swift service and querying its loopback endpoint. The included parity script compares that endpoint with the FP32 checkpoint on a small synthetic sample. [Repository and instructions](https://github.com/althere-ma/K1A-em).
