# K1A-em

*Knowledge on One Accelerator — embeddings*

K1A-em runs [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) locally on Apple silicon. It exports the transformer as a Core AI model in FP16, prefers the Neural Engine for inference, and serves 1024-dimensional unit vectors through a local HTTP endpoint.

Read the [technical article on the Neural Engine port](docs/neural-engine-port.md) for the conversion details, measurements, and deployment limits.

## Run on a Mac

Use an Apple silicon Mac with macOS 27 or later and Xcode 27 or later. Conversion requires arm64 Python 3.14 and several GB of temporary disk and memory. Serving the converted model requires Swift and Core AI.

Install the conversion dependencies in a virtual environment and download the pinned public checkpoint.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/hf download Qwen/Qwen3-Embedding-0.6B \
  config.json model.safetensors tokenizer.json tokenizer_config.json \
  --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 \
  --local-dir weights/qwen3-embedding-0.6b
```

Convert the checkpoint offline. The output directory must be new.

```sh
HF_HUB_OFFLINE=1 USE_OS_COREAI=1 .venv/bin/python scripts/convert_ane.py \
  --weights weights/qwen3-embedding-0.6b --out artifacts/k1a
```

Build and launch the local service. Initial Core AI specialization can take several minutes.

```sh
swift build -c release
.build/release/k1a-em \
  --model artifacts/k1a/K1A.aimodel \
  --embed artifacts/k1a/embed.f16 \
  --tokenizer weights/qwen3-embedding-0.6b/tokenizer.json
```

Send a request from another terminal.

```sh
curl -fsS http://127.0.0.1:8080/api/embed \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-embedding:0.6b-k1a","input":["The observatory measures distant stars."]}'
```

`GET /health` reports readiness after specialization. `POST /api/embed` accepts a string or up to 32 strings and returns an `embeddings` array. The server implements this subset of the Ollama embedding API. It listens on loopback and truncates each input to 1,024 tokens including the end-of-text token. Keep the model identifier distinct from other Qwen3 deployments when indexing or querying existing vectors.

For a reproducible smoke check, compare the response vectors with the same checkpoint run in FP32.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python scripts/check_parity.py \
  --weights weights/qwen3-embedding-0.6b
```

## What runs on the Neural Engine

The export uses a channels-first layout and fixed 128, 256, 512 and 1,024-token functions. The smallest fitting function handles each input. The Swift process tokenizes text, reads token vectors from a memory-mapped FP16 table, builds the mask and rotary tables, and pools and normalizes the final real token. The Core AI model runs the transformer layers. Its configuration expresses a preference for the Neural Engine. Use the Core AI Instruments template to verify device placement on your Mac.

RMSNorm in the exported graph scales activations before squaring to limit FP16 overflow. It applies the original epsilon in the scaled domain, so the resulting operation approximates the checkpoint's RMSNorm.

## Reference measurements

These are measurements of the original K1A build from December 2026. They describe the recorded hardware and workload.

| Measurement | Result |
| --- | ---: |
| Cosine similarity to the Hugging Face FP32 reference, 380 synthetic texts | 0.9995 minimum, 0.9999 median |
| Packed Core AI model and separate token table | 891 MB and 311 MB |
| First specialization, M4 Pro | 329 s |
| Sustained throughput, M4 Pro, requests of 32 texts | 37.6 requests/min, batch p95 3.49 s |
| Qwen4 generation throughput while K1A ran at saturation on the same M4 Pro | approximately 11% lower |

Kernel telemetry and power measurements confirmed Neural Engine activity under load with negligible GPU activity from the embedding workload. Concurrent GPU generation still slowed down at saturation. Check your own workload before choosing a backend.

## Upstream work

- [Qwen3-Embedding-0.6B model card and weights](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3). The checkpoint is distributed upstream under Apache-2.0.
- [Deploying Transformers on the Apple Neural Engine](https://machinelearning.apple.com/research/neural-engine-transformers) and [Apple's reference implementation](https://github.com/apple-aiml-research/ml-ane-transformers). K1A applies the layout, pointwise convolutions and head-wise attention formulation to Qwen3.
- [Core AI Torch conversion tools](https://apple.github.io/coreai-torch/) and the [GPT-2 byte-to-Unicode mapping](https://github.com/openai/gpt-2/blob/master/src/encoder.py) used by byte-level BPE.

K1A-em is an independent project. Model weights and converted assets are built locally from the pinned upstream checkpoint.
