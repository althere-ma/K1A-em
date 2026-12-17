#!/usr/bin/env python3
"""Convert a local Qwen3-Embedding-0.6B checkpoint to the K1A Core AI asset."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

BUCKETS = (128, 256, 512, 1024)
D, H, KV, HD, THETA = 1024, 16, 8, 128, 1e6


def bucket_key(b):
    return "L%d" % b


def rope_tables(L):
    """Build the two Qwen3 rotary tables in FP32 before export."""
    import torch
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
    ang = torch.arange(L, dtype=torch.float32)[None, :] * inv[:, None]          # [64, L]
    emb = torch.cat([ang, ang], dim=0)                                            # [128, L]
    return emb.cos().reshape(1, HD, 1, L), emb.sin().reshape(1, HD, 1, L)


def mask_table(n, L):
    """Construct a causal mask with padded keys hidden from every query."""
    import torch
    k = torch.arange(L)[:, None]
    q = torch.arange(L)[None, :]
    m = torch.where((k <= q) & (k < n), 0.0, -1e4)
    return m.reshape(1, L, 1, L)


def build_model(weights, dtype):
    import torch
    import torch.nn as nn
    from transformers import AutoModel

    base = AutoModel.from_pretrained(weights, local_files_only=True, torch_dtype=torch.float32)
    sd = base.state_dict()
    cfg = base.config
    assert (cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (D, H, KV, HD)
    eps = cfg.rms_norm_eps
    sc = HD ** -0.5

    def conv(w):
        c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=False)
        c.weight.data = w[:, :, None, None].clone()
        return c

    def vec(w):
        return nn.Parameter(w.clone().reshape(1, -1, 1, 1), requires_grad=False)

    def rms(x, w):
        # Preserve the measured K1A graph. Scaling bounds the FP16 squares.
        # Keeping eps constant in the scaled domain approximates upstream RMSNorm.
        s = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-2)
        xs = x / s
        return xs * torch.rsqrt((xs * xs).mean(dim=1, keepdim=True) + eps) * w

    def rope(x, cos, sin):
        half = HD // 2
        return x * cos + torch.cat([-x[:, half:], x[:, :half]], dim=1) * sin

    class Layer(nn.Module):
        def __init__(self, i):
            super().__init__()
            p = "layers.%d." % i
            self.ln1, self.ln2 = vec(sd[p + "input_layernorm.weight"]), vec(sd[p + "post_attention_layernorm.weight"])
            self.qn, self.kn = vec(sd[p + "self_attn.q_norm.weight"]), vec(sd[p + "self_attn.k_norm.weight"])
            self.q, self.k, self.v, self.o = (conv(sd[p + "self_attn.%s_proj.weight" % n]) for n in "qkvo")
            self.g, self.u, self.d = (conv(sd[p + "mlp.%s_proj.weight" % n]) for n in ("gate", "up", "down"))

        def forward(self, x, mask, cos, sin):
            y = rms(x, self.ln1)
            q, k, v = self.q(y), self.k(y), self.v(y)
            ks, vs = [], []
            for j in range(KV):
                kh = rope(rms(k[:, j * HD:(j + 1) * HD], self.kn), cos, sin)
                ks.append(kh.transpose(1, 3))                                   # [1, L, 1, HD]
                vs.append(v[:, j * HD:(j + 1) * HD])
            outs = []
            for i in range(H):
                qh = rope(rms(q[:, i * HD:(i + 1) * HD], self.qn), cos, sin)
                w = torch.einsum("bchq,bkhc->bkhq", qh, ks[i // (H // KV)]) * sc + mask
                w = torch.softmax(w, dim=1)
                outs.append(torch.einsum("bkhq,bchk->bchq", w, vs[i // (H // KV)]))
            x = x + self.o(torch.cat(outs, dim=1))
            y = rms(x, self.ln2)
            return x + self.d(torch.nn.functional.silu(self.g(y)) * self.u(y))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(Layer(i) for i in range(cfg.num_hidden_layers))
            self.norm = vec(sd["norm.weight"])

        def forward(self, h, mask, cos, sin):
            x = h
            for l in self.layers:
                x = l(x, mask, cos, sin)
            return rms(x, self.norm)

    emb = sd["embed_tokens.weight"]
    m = Model().to(dtype).eval()
    del base
    return m, emb


def embed_input(emb, ids, L, dtype):
    import torch
    h = torch.zeros(1, D, 1, L, dtype=dtype)
    h[0, :, 0, :len(ids)] = emb[torch.tensor(ids)].t().to(dtype)
    return h


def export(model, table, output):
    import torch
    import coreai_torch

    length = BUCKETS[0]
    cos, sin = rope_tables(length)
    inputs = (
        embed_input(table, [0, 1], length, torch.float16),
        mask_table(2, length).half(),
        cos.half(),
        sin.half(),
    )
    tokens = torch.export.Dim("tokens", min=2, max=BUCKETS[-1])
    exported = torch.export.export(
        model, args=inputs, dynamic_shapes=({3: tokens}, {1: tokens, 3: tokens}, {3: tokens}, {3: tokens})
    ).run_decompositions(coreai_torch.get_decomp_table())
    program = coreai_torch.TorchConverter().add_exported_program(
        exported, input_names=["h", "mask", "cos", "sin"], output_names=["hidden"], entrypoint_name="embed"
    ).to_coreai()
    program.set_static_shape_config("embed", {
        bucket_key(b): {"h": (1, D, 1, b), "mask": (1, b, 1, b), "cos": (1, HD, 1, b), "sin": (1, HD, 1, b)}
        for b in BUCKETS
    })
    program.save_asset(output / "K1A.aimodel")

    array = table.detach().to(torch.float16).contiguous().numpy()
    table_path = output / "embed.f16"
    array.tofile(table_path)
    with table_path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    metadata = {"rows": array.shape[0], "dim": array.shape[1], "dtype": "float16", "sha256": digest}
    (output / "embed.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Local Hugging Face checkpoint directory.")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the converted model and table.")
    args = parser.parse_args()
    if not (args.weights / "model.safetensors").is_file() or not (args.weights / "config.json").is_file():
        parser.error("--weights must contain model.safetensors and config.json")
    if args.out.exists() or args.out.is_symlink():
        parser.error("--out must be a new directory")

    import torch

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), tempfile.TemporaryDirectory(prefix=".k1a-", dir=args.out.parent) as temp:
        output = Path(temp) / "asset"
        output.mkdir()
        model, table = build_model(args.weights, torch.float16)
        export(model, table, output)
        output.rename(args.out)
    print(f"Saved K1A.aimodel, embed.f16, and embed.json in {args.out}")


if __name__ == "__main__":
    main()
