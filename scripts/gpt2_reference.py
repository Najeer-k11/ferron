#!/usr/bin/env python3
"""Independent GPT-2 forward pass in numpy (float64), used to check Ferron.

Parses model.safetensors itself (no Ferron code involved), runs the model
on fixed prompts and writes a compact fingerprint to
crates/ferron-models/tests/fixtures/gpt2_reference.json:
  - per position: the top-10 token ids with logits, the logits of 16 fixed
    probe ids, and the log-sum-exp of the logits;
  - a 20-token greedy continuation with the logit margin of each choice.

Usage: python3 -I scripts/gpt2_reference.py [data/gpt2]
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent.parent
model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "data/gpt2"
out = root / "crates/ferron-models/tests/fixtures/gpt2_reference.json"

raw = (model_dir / "model.safetensors").read_bytes()
(n,) = struct.unpack("<Q", raw[:8])
header = json.loads(raw[8 : 8 + n])
data = raw[8 + n :]
W = {}
for name, info in header.items():
    if name == "__metadata__":
        continue
    assert info["dtype"] == "F32", info
    b, e = info["data_offsets"]
    W[name] = np.frombuffer(data[b:e], "<f4").reshape(info["shape"]).astype(np.float64)

D, H = W["wte.weight"].shape[1], W["wte.weight"].shape[1] // 64
L = sum(1 for k in W if k.endswith(".ln_1.weight"))

def layer_norm(x, w, b):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * w + b

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

def logits(ids):
    T = len(ids)
    x = W["wte.weight"][ids] + W["wpe.weight"][:T]
    causal = np.triu(np.full((T, T), -np.inf), 1)
    for l in range(L):
        p = f"h.{l}."
        a = layer_norm(x, W[p + "ln_1.weight"], W[p + "ln_1.bias"])
        qkv = a @ W[p + "attn.c_attn.weight"] + W[p + "attn.c_attn.bias"]
        q, k, v = (m.reshape(T, H, D // H).transpose(1, 0, 2) for m in np.split(qkv, 3, -1))
        s = q @ k.transpose(0, 2, 1) / np.sqrt(D // H) + causal
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        y = (s @ v).transpose(1, 0, 2).reshape(T, D)
        x = x + y @ W[p + "attn.c_proj.weight"] + W[p + "attn.c_proj.bias"]
        m = layer_norm(x, W[p + "ln_2.weight"], W[p + "ln_2.bias"])
        m = gelu(m @ W[p + "mlp.c_fc.weight"] + W[p + "mlp.c_fc.bias"])
        x = x + m @ W[p + "mlp.c_proj.weight"] + W[p + "mlp.c_proj.bias"]
    x = layer_norm(x, W["ln_f.weight"], W["ln_f.bias"])
    return x @ W["wte.weight"].T

PROBES = [0, 1, 11, 13, 198, 262, 290, 314, 1101, 3303, 5000, 12345, 25000, 40000, 50000, 50256]
prompts = {
    # "Hello, I'm a language model,"
    "hello": [15496, 11, 314, 1101, 257, 3303, 2746, 11],
    # "I enjoy walking with my cute dog"
    "dog": [40, 2883, 6155, 351, 616, 13779, 3290],
}
cases = {}
for name, ids in prompts.items():
    z = logits(ids)
    positions = []
    for row in z:
        top = np.argsort(-row)[:10]
        lse = row.max() + np.log(np.exp(row - row.max()).sum())
        positions.append({
            "top_ids": top.tolist(),
            "top_logits": row[top].tolist(),
            "probe_logits": row[PROBES].tolist(),
            "logsumexp": float(lse),
        })
    tokens, margins = list(ids), []
    for _ in range(20):
        row = logits(tokens)[-1]
        a, b = np.argsort(-row)[:2]
        margins.append(float(row[a] - row[b]))
        tokens.append(int(a))
    cases[name] = {
        "ids": ids,
        "positions": positions,
        "greedy": tokens[len(ids):],
        "greedy_margins": margins,
    }
    print(name, "greedy:", tokens[len(ids):], "min margin %.4f" % min(margins))

out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"probes": PROBES, "cases": cases}))
print("wrote", out, out.stat().st_size, "bytes")
