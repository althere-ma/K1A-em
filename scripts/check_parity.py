#!/usr/bin/env python3
"""Compare the local server with the FP32 checkpoint on a few synthetic inputs."""

import argparse
import json
import math
import unicodedata
from pathlib import Path
from urllib.request import Request, urlopen

SAMPLES = (
    "The observatory opened a new exhibit on nearby stars.",
    "Маяк на берегу зажёгся после заката.",
    "A café by the station serves tea and fresh bread.",
    "研究チームは新しい測定結果を比較しました。",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--name", default="qwen3-embedding:0.6b-k1a")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be from 1 to 65535")

    import torch
    from transformers import AutoModel, AutoTokenizer

    request = Request(
        f"http://127.0.0.1:{args.port}/api/embed",
        data=json.dumps({"model": args.name, "input": SAMPLES}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        embeddings = json.load(response)["embeddings"]
    if len(embeddings) != len(SAMPLES):
        raise SystemExit("Incorrect number of embeddings")
    for vector in embeddings:
        if len(vector) != 1024 or not all(math.isfinite(value) for value in vector):
            raise SystemExit("Expected a finite 1024-dimensional embedding")
        if not math.isclose(math.hypot(*vector), 1.0, rel_tol=1e-4):
            raise SystemExit("Expected a unit-length embedding")

    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModel.from_pretrained(
        args.weights, local_files_only=True, torch_dtype=torch.float32, attn_implementation="sdpa"
    ).eval()
    cosines = []
    with torch.inference_mode():
        for sample, embedding in zip(SAMPLES, embeddings):
            encoded = tokenizer(unicodedata.normalize("NFC", sample), return_tensors="pt")
            hidden = model(**encoded).last_hidden_state[0, -1].float()
            similarity = torch.nn.functional.cosine_similarity(hidden, torch.tensor(embedding), dim=0).item()
            cosines.append(similarity)
    print("Cosine similarity:", ", ".join(f"{value:.6f}" for value in cosines))
    if not all(math.isfinite(value) and value >= 0.99 for value in cosines):
        raise SystemExit("At least one sample fell below the smoke-check threshold of 0.99")


if __name__ == "__main__":
    main()
