"""Matched PyTorch AdamW GPT-2 Baseline on FineWeb-Edu (1-to-1 with scalable_tagi/train_gpt2.py).

Architecture matches build_gpt2() in scalable_tagi/models.py parameter-for-parameter:
  - Embedding(50257, 768)
  - 4x [RMSNorm -> Causal RoPE MHA(8H, 768D, QKV+O no bias) -> Residual,
        RMSNorm -> 3-layer ReLU FFN(768->1024->1024->768, no bias) -> Residual]
  - Final RMSNorm(768) -> untied Linear(768, 50257, bias=True)
Evaluation matches eval_lm() identically: seed=12345, 50 batches of (B=16, T=64) = 51,200 tokens.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 50257


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def precompute_rope(seq_len: int, head_dim: int, base: float = 10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, Dh)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalRoPEAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q = apply_rope(q, cos[:, :, :T, :], sin[:, :, :T, :])
        k = apply_rope(k, cos[:, :, :T, :], sin[:, :, :T, :])
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(y)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, ffn_hidden: int):
        super().__init__()
        self.rn1 = RMSNorm(embed_dim)
        self.attn = CausalRoPEAttention(embed_dim, num_heads)
        self.rn2 = RMSNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_hidden, bias=False)
        self.fc2 = nn.Linear(ffn_hidden, ffn_hidden, bias=False)
        self.fc3 = nn.Linear(ffn_hidden, embed_dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.rn1(x), cos, sin)
        h = F.relu(self.fc1(self.rn2(x)))
        h = F.relu(self.fc2(h))
        x = x + self.fc3(h)
        return x


class MatchedGPT2(nn.Module):
    def __init__(self, vocab_size: int = 50257, num_layers: int = 4, embed_dim: int = 768,
                 num_heads: int = 8, ffn_hidden: int = 1024, seq_len: int = 64, head_bias: bool = True):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads, ffn_hidden) for _ in range(num_layers)])
        self.rn_f = RMSNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=head_bias)
        cos, sin = precompute_rope(seq_len, embed_dim // num_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        return self.head(self.rn_f(x))


def get_batch(data: np.memmap, batch_size: int, seq_len: int):
    ix = np.random.randint(0, len(data) - seq_len - 1, size=batch_size)
    x = np.stack([data[i : i + seq_len] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1 : i + 1 + seq_len] for i in ix]).astype(np.int64)
    return x, y


@torch.no_grad()
def eval_lm(model: nn.Module, val_data: np.memmap, batch_size: int, seq_len: int, n_iters: int, device: torch.device):
    model.eval()
    rng_state = np.random.get_state()
    np.random.seed(12345)
    ce_sum = 0.0
    err_sum = 0.0
    brier_sum = 0.0
    all_conf = []
    all_corr = []
    for _ in range(n_iters):
        x_np, y_np = get_batch(val_data, batch_size, seq_len)
        x = torch.from_numpy(x_np).to(device, non_blocking=True)
        y = torch.from_numpy(y_np).reshape(-1).to(device, non_blocking=True)
        logits = model(x).reshape(-1, VOCAB_SIZE)
        log_p = F.log_softmax(logits.float(), dim=-1)
        p = log_p.exp()
        p_true = p[torch.arange(y.numel(), device=device), y]
        ce_sum += float(-log_p[torch.arange(y.numel(), device=device), y].mean().item())
        max_p, preds = p.max(dim=-1)
        err_sum += float((preds != y).float().mean().item())
        brier_sum += float((p.pow(2).sum(dim=-1) - 2.0 * p_true + 1.0).mean().item())
        all_conf.append(max_p.cpu().numpy())
        all_corr.append((preds == y).cpu().numpy().astype(np.float64))
    np.random.set_state(rng_state)
    model.train()

    conf = np.concatenate(all_conf).astype(np.float64)
    corr = np.concatenate(all_corr)
    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    n_all = len(conf)
    for i in range(15):
        lo, hi = bins[i], bins[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n_all) * abs(float(corr[m].mean()) - float(conf[m].mean()))

    val_ce = ce_sum / n_iters
    return {
        "ce": val_ce,
        "ppl": math.exp(min(val_ce, 20.0)),
        "err1": err_sum / n_iters,
        "ece": float(ece),
        "brier": brier_sum / n_iters,
        "prob_sum": 1.0,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--data_dir", type=str, default="/home/mf/data/fineweb_200m")
    p.add_argument("--out_dir", type=str, default="/home/mf/cap-free/runs_scalable/baselines")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq_len", type=int, default=64)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--embed_dim", type=int, default=768)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--ffn_hidden", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min_frac", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--log_every", type=int, default=2000)
    p.add_argument("--eval_every", type=int, default=5000)
    p.add_argument("--eval_iters", type=int, default=50)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    train_data = np.memmap(os.path.join(args.data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r")

    model = MatchedGPT2(
        vocab_size=VOCAB_SIZE,
        num_layers=args.num_layers,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        ffn_hidden=args.ffn_hidden,
        seq_len=args.seq_len,
        head_bias=True,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    decay_params = [p for n, p in model.named_parameters() if p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": args.weight_decay},
         {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=True,
    )

    print(
        f"[{args.tag}] AdamW GPT-2 L={args.num_layers} H={args.num_heads} D={args.embed_dim} "
        f"FFN={args.ffn_hidden} params={n_params:,} B={args.batch_size} T={args.seq_len} "
        f"steps={args.steps} lr={args.lr} wd={args.weight_decay}",
        flush=True,
    )

    def lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * float(step + 1) / float(max(args.warmup_steps, 1))
        p_frac = min(max((step - args.warmup_steps) / float(max(args.steps - args.warmup_steps, 1)), 0.0), 1.0)
        cos_v = 0.5 * (1.0 + math.cos(math.pi * p_frac))
        return args.lr * (args.min_frac + (1.0 - args.min_frac) * cos_v)

    hist = []
    best_ce = float("inf")
    t0 = time.time()

    for step in range(args.steps + 1):
        if step % args.eval_every == 0:
            ev = eval_lm(model, val_data, args.batch_size, args.seq_len, args.eval_iters, device)
            ev["step"] = step
            hist.append(ev)
            print(
                f"[{args.tag}] step {step:6d} | VAL ce {ev['ce']:.4f} ppl {ev['ppl']:.1f} "
                f"err {ev['err1']*100:.2f}% ece {ev['ece']:.4f} brier {ev['brier']:.4f}",
                flush=True,
            )
            if step > 0 and ev["ce"] < best_ce:
                best_ce = ev["ce"]
                torch.save({"model": model.state_dict(), "step": step, "ce": best_ce},
                           os.path.join(args.out_dir, f"{args.tag}_best.pt"))

        if step == args.steps:
            break

        lr_t = lr_at(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_t

        x_np, y_np = get_batch(train_data, args.batch_size, args.seq_len)
        x = torch.from_numpy(x_np).to(device, non_blocking=True)
        y = torch.from_numpy(y_np).reshape(-1).to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x).reshape(-1, VOCAB_SIZE)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if (step + 1) % args.log_every == 0:
            dt = time.time() - t0
            print(
                f"[{args.tag}] step {step+1:6d}/{args.steps} tr_ce {loss.item():.4f} lr {lr_t:.2e} "
                f"{dt/(step+1)*1000:.2f}ms/it ({dt/60:.2f}m)",
                flush=True,
            )

    torch.save({"model": model.state_dict(), "args": vars(args)},
               os.path.join(args.out_dir, f"{args.tag}_final.pt"))
    wall_min = (time.time() - t0) / 60.0
    out_p = os.path.join(args.out_dir, f"{args.tag}.json")
    with open(out_p, "w") as f:
        json.dump({"args": vars(args), "n_params": n_params, "wall_min": wall_min, "best_ce": best_ce, "hist": hist}, f, indent=2)
    print(f"[{args.tag}] DONE wall={wall_min:.2f}m best_ce={best_ce:.4f} -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
