"""PyTorch counterpart of coder/examples/step_profile.rs and
crates/ferron/examples/bench_gemm_shapes.rs, for a like-for-like comparison.

Times one training micro-step (forward, cross-entropy, backward, zeroing
gradients) of the same GPT: 17.3M parameters, width 384, 6 layers, 6 heads,
16384-token vocabulary, 1024 context, batch 2 x 1024 tokens, tied embedding,
tanh GELU. Then the same GEMM shapes in FP32.

python3 scripts/bench_pytorch_gpt.py
"""

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB, CTX, WIDTH, LAYERS, HEADS = 16384, 1024, 384, 6, 6
BATCH, SEQ, STEPS = 2, 1024, 8


class Block(nn.Module):
    def __init__(self, fused):
        super().__init__()
        self.fused = fused
        self.ln_1 = nn.LayerNorm(WIDTH)
        self.c_attn = nn.Linear(WIDTH, 3 * WIDTH)
        self.attn_proj = nn.Linear(WIDTH, WIDTH)
        self.ln_2 = nn.LayerNorm(WIDTH)
        self.c_fc = nn.Linear(WIDTH, 4 * WIDTH)
        self.mlp_proj = nn.Linear(4 * WIDTH, WIDTH)
        mask = torch.full((CTX, CTX), float("-inf")).triu(1)
        self.register_buffer("mask", mask, persistent=False)

    def attention(self, x):
        n, t, d = x.shape
        q, k, v = self.c_attn(x).split(d, dim=-1)
        q, k, v = (z.view(n, t, HEADS, d // HEADS).transpose(1, 2) for z in (q, k, v))
        if self.fused:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:  # spelled out, as Ferron did before its fused kernel
            s = q @ k.transpose(-2, -1) / math.sqrt(d // HEADS) + self.mask[:t, :t]
            y = s.softmax(-1) @ v
        return self.attn_proj(y.transpose(1, 2).reshape(n, t, d))

    def forward(self, x):
        x = x + self.attention(self.ln_1(x))
        return x + self.mlp_proj(F.gelu(self.c_fc(self.ln_2(x)), approximate="tanh"))


class Gpt(nn.Module):
    def __init__(self, fused):
        super().__init__()
        self.wte = nn.Embedding(VOCAB, WIDTH)
        self.wpe = nn.Embedding(CTX, WIDTH)
        self.blocks = nn.ModuleList(Block(fused) for _ in range(LAYERS))
        self.ln_f = nn.LayerNorm(WIDTH)

    def forward(self, ids):
        x = self.wte(ids) + self.wpe(torch.arange(ids.shape[1], device=ids.device))
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x) @ self.wte.weight.t()


def micro_step_ms(fused, tf32, bf16, compiled):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.manual_seed(0)
    model = Gpt(fused).cuda()
    run = torch.compile(model) if compiled else model
    ids = torch.randint(0, VOCAB, (BATCH, SEQ + 1), device="cuda")
    x, y = ids[:, :-1], ids[:, 1:]

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            logits = run(x)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB).float(), y.reshape(-1))
        loss.backward()
        model.zero_grad(set_to_none=True)
        return loss.item()  # waits for the GPU, as Ferron's profile does

    for _ in range(3):  # warm-up (and compilation)
        step()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(STEPS):
        step()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / STEPS


def gemm_tflops():
    torch.backends.cuda.matmul.allow_tf32 = False
    shapes = [  # (a, b, how) exactly as in bench_gemm_shapes.rs
        ((2048, 384), (384, 1536), "nn"),
        ((2048, 1536), (1536, 384), "nn"),
        ((2048, 384), (2048, 1536), "tn"),
        ((2048, 1536), (384, 1536), "nt"),
        ((2048, 384), (384, 1152), "nn"),
        ((2048, 384), (16384, 384), "nt"),
        ((2048, 16384), (16384, 384), "nn"),
        ((2048, 16384), (2048, 384), "tn"),
        ((12, 1024, 64), (12, 1024, 64), "nt"),
        ((12, 1024, 1024), (12, 1024, 64), "nn"),
        ((12, 1024, 1024), (12, 1024, 64), "tn"),
    ]
    flops = secs = 0.0
    for sa, sb, how in shapes:
        a, b = torch.randn(sa, device="cuda"), torch.randn(sb, device="cuda")
        f = {
            "nn": lambda: a @ b,
            "nt": lambda: a @ b.transpose(-2, -1),
            "tn": lambda: a.transpose(-2, -1) @ b,
        }[how]
        c = f()
        torch.cuda.synchronize()
        reps, start = 0, time.perf_counter()
        while time.perf_counter() - start < 0.3 or reps < 5:
            f()
            reps += 1
        torch.cuda.synchronize()
        s = (time.perf_counter() - start) / reps
        k = sa[-2] if how == "tn" else sa[-1]
        flops += 2 * c.numel() * k
        secs += s
    return flops / secs / 1e12, secs * 1000


if __name__ == "__main__":
    print(f"PyTorch {torch.__version__}, {torch.cuda.get_device_name()}")
    tf, ms = gemm_tflops()
    print(f"FP32 GEMM, training shapes: {ms:.2f} ms total, {tf:.2f} TFLOP/s")
    configs = [
        ("FP32, attention spelled out", dict(fused=False, tf32=False, bf16=False, compiled=False)),
        ("FP32, fused attention (SDPA)", dict(fused=True, tf32=False, bf16=False, compiled=False)),
        ("TF32 tensor cores + SDPA", dict(fused=True, tf32=True, bf16=False, compiled=False)),
        ("BF16 autocast + SDPA", dict(fused=True, tf32=True, bf16=True, compiled=False)),
        ("BF16 + SDPA + torch.compile", dict(fused=True, tf32=True, bf16=True, compiled=True)),
    ]
    for name, cfg in configs:
        try:
            ms = micro_step_ms(**cfg)
            print(f"{name:<32} {ms:7.1f} ms/micro-step  {BATCH * SEQ / ms * 1000:8.0f} tok/s")
        except Exception as e:  # e.g. torch.compile unsupported here
            print(f"{name:<32} failed: {type(e).__name__}: {str(e).splitlines()[0][:100]}")
