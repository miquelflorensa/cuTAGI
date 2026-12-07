"""Properly tuned nanoGPT-style AdamW GPT-2 Baseline (1-to-1 matched architecture & data).

Fixes the two under-tuning issues in v1:
  1. Standard GPT-2 init: Normal(0, 0.02) on emb/linear, 0.02/sqrt(2*L) on residual out projs
  2. No weight decay on emb.weight, head.weight, head.bias, or RMSNorm (wd=0.1 only on block matrices)
  3. Standard nanoGPT lr=6e-4, 2k warmup + cosine decay to 6e-5 (10%), betas=(0.9, 0.95), clip=1.0
"""

import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/mf/cap-free/baselines_pytorch")
from train_gpt2_baseline import MatchedGPT2, VOCAB_SIZE, eval_lm, get_batch


def init_gpt2_weights(model: MatchedGPT2, num_layers: int):
    resid_std = 0.02 / math.sqrt(2.0 * num_layers)
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            std = resid_std if (name.endswith("attn.proj") or name.endswith("fc3")) else 0.02
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", type=str, default="GPT2_100k_adamw_tuned_s44")
    p.add_argument("--data_dir", type=str, default="/home/mf/data/fineweb_200m")
    p.add_argument("--out_dir", type=str, default="/home/mf/cap-free/runs_scalable/baselines")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq_len", type=int, default=64)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--embed_dim", type=int, default=768)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--ffn_hidden", type=int, default=1024)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min_frac", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=2000)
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
    init_gpt2_weights(model, args.num_layers)
    n_params = sum(p.numel() for p in model.parameters())

    decay_params, nodecay_params = [], []
    for n, param in model.named_parameters():
        if param.ndim >= 2 and not n.startswith("emb.") and not n.startswith("head."):
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": args.weight_decay},
         {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=True,
    )
    print(
        f"[{args.tag}] Tuned AdamW GPT-2 params={n_params:,} (decay={sum(p.numel() for p in decay_params):,}, "
        f"nodecay={sum(p.numel() for p in nodecay_params):,}) lr={args.lr} wd={args.weight_decay} warmup={args.warmup_steps}",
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
