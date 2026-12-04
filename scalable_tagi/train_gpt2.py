"""Clean 1-to-1 Scalable TAGI GPT-2 training & LM calibration harness on FineWeb-Edu."""

import argparse
import json
import math
import os
import time

import numpy as np
import tiktoken
import pytagi
from pytagi.nn import OutputUpdater

from scalable_tagi.metrics import compute_ece_mce
from scalable_tagi.models import build_gpt2

VOCAB_SIZE = 50257


def get_batch(data: np.memmap, batch_size: int, seq_len: int):
    ix = np.random.randint(0, len(data) - seq_len - 1, size=batch_size)
    x = np.stack([data[i : i + seq_len] for i in ix])
    y = np.stack([data[i + 1 : i + 1 + seq_len] for i in ix])
    return x.reshape(batch_size, seq_len, 1).astype(np.float32), y.reshape(-1).astype(np.int32)


def max_causal_var_qk(net) -> float:
    qk_max = 0.0
    for scores in net.get_attention_scores().values():
        causal = np.tril(np.ones((scores.timestep, scores.timestep), bool))
        qk_max = max(qk_max, float(scores.var_qk[..., causal].max()))
    return qk_max


def eval_lm(net, val_data: np.memmap, batch_size: int, seq_len: int, n_iters: int):
    net.eval()
    rng_state = np.random.get_state()
    np.random.seed(12345)
    ce_sum = 0.0
    err_sum = 0.0
    psum_sum = 0.0
    brier_sum = 0.0
    epivar_sum = 0.0
    all_conf = []
    all_corr = []
    n_tok = batch_size * seq_len
    rows = np.arange(n_tok)
    for _ in range(n_iters):
        x, y = get_batch(val_data, batch_size, seq_len)
        m_pred, v_pred = net(x)
        probs = np.asarray(m_pred[: n_tok * VOCAB_SIZE], dtype=np.float32).reshape(n_tok, VOCAB_SIZE)
        v_a = np.maximum(np.asarray(v_pred[: n_tok * VOCAB_SIZE], dtype=np.float32).reshape(n_tok, VOCAB_SIZE), 0.0)
        p_true = np.clip(probs[rows, y].astype(np.float64), 1e-12, 1.0)
        ce_sum += float(-np.mean(np.log(p_true)))
        preds = probs.argmax(axis=1)
        err_sum += float(np.mean(preds != y))
        psum_sum += float(np.mean(probs.sum(axis=1)))
        brier_sum += float(np.mean(np.sum(probs.astype(np.float64) ** 2, axis=1) - 2.0 * p_true + 1.0))
        epivar_sum += float(np.mean(np.sum(v_a, axis=1)))
        all_conf.append(probs.max(axis=1))
        all_corr.append((preds == y).astype(np.float64))
    np.random.set_state(rng_state)
    net.train()

    # 15-bin ECE directly from (max_prob, correct)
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
        "epivar": epivar_sum / n_iters,
        "prob_sum": psum_sum / n_iters,
    }


def generate_sample(net, enc, prompt: str, batch_size: int, seq_len: int, max_new: int = 40, top_k: int = 20):
    net.eval()
    rng_state = np.random.get_state()
    np.random.seed(42)
    ids = enc.encode_ordinary(prompt) or [enc.eot_token]
    ctx = ids[-seq_len:]
    pos = len(ctx) - 1
    x = np.zeros((batch_size, seq_len, 1), dtype=np.float32)
    x[0, : len(ctx), 0] = ctx
    m_pred, v_pred = net(x)
    probs = m_pred.reshape(batch_size, seq_len, VOCAB_SIZE)[0, pos]
    stds = np.sqrt(np.maximum(v_pred.reshape(batch_size, seq_len, VOCAB_SIZE)[0, pos], 0.0))
    top5 = np.argsort(probs)[-5:][::-1]
    top5_str = ", ".join(f"{enc.decode([int(t)])!r}:{probs[t]:.3f}±{stds[t]:.3f}" for t in top5)

    gen_greedy = list(ids)
    for _ in range(max_new):
        c = gen_greedy[-seq_len:]
        x[0, :, 0] = 0
        x[0, : len(c), 0] = c
        m_p, _ = net(x)
        pr = m_p.reshape(batch_size, seq_len, VOCAB_SIZE)[0, len(c) - 1]
        gen_greedy.append(int(np.argmax(pr)))

    gen_samp = list(ids)
    for _ in range(max_new):
        c = gen_samp[-seq_len:]
        x[0, :, 0] = 0
        x[0, : len(c), 0] = c
        m_p, _ = net(x)
        pr = np.maximum(m_p.reshape(batch_size, seq_len, VOCAB_SIZE)[0, len(c) - 1], 0.0)
        tk = np.argsort(pr)[-top_k:]
        p_tk = pr[tk]
        p_tk = p_tk / max(float(p_tk.sum()), 1e-12)
        gen_samp.append(int(np.random.choice(tk, p=p_tk)))

    np.random.set_state(rng_state)
    net.train()
    return top5_str, enc.decode(gen_greedy), enc.decode(gen_samp)


def eta_schedule(step: int, total_steps: int, eta0: float, sched: str, min_frac: float) -> float:
    if sched == "const":
        return eta0
    p = min(max(float(step) / float(max(total_steps, 1)), 0.0), 1.0)
    cos_v = 0.5 * (1.0 + math.cos(math.pi * p))
    return eta0 * (min_frac + (1.0 - min_frac) * cos_v)


def main():
    p = argparse.ArgumentParser(description="Scalable TAGI GPT-2 Training")
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--data_dir", type=str, default="/home/mf/data/fineweb_200m")
    p.add_argument("--out_dir", type=str, default="/home/mf/cap-free/runs_scalable")
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq_len", type=int, default=64)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--embed_dim", type=int, default=768)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--ffn_hidden", type=int, default=1024)
    p.add_argument("--embed_scale", type=float, default=0.15)
    p.add_argument("--act", choices=["relu", "mixture_relu"], default="relu")
    p.add_argument("--g", type=float, default=0.5)
    p.add_argument("--g_norm", type=float, default=0.5)
    p.add_argument("--g_head", type=float, default=1.0)
    p.add_argument("--head_bias", type=int, default=1)
    p.add_argument("--eta", type=float, default=0.01)
    p.add_argument("--eta_sched", choices=["cos", "const"], default="const")
    p.add_argument("--min_frac", type=float, default=0.1)
    p.add_argument("--calib_steps", type=int, default=1)
    p.add_argument("--retract", type=int, default=1)
    p.add_argument("--exact_rank1", type=int, default=1)
    p.add_argument("--lowrank_cov", type=int, default=1)
    p.add_argument("--attn_cfsoftmax", type=int, default=1)
    p.add_argument("--tf32", type=int, default=1)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--log_every", type=int, default=1000)
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--ckpt_every", type=int, default=10000)
    p.add_argument("--sample_every", type=int, default=10000)
    p.add_argument("--prompt", type=str, default="The solar system consists of")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(args.seed)
    pytagi.manual_seed(args.seed)
    enc = tiktoken.get_encoding("gpt2")

    train_data = np.memmap(os.path.join(args.data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r")

    net = build_gpt2(
        vocab_size=VOCAB_SIZE,
        num_layers=args.num_layers,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        ffn_hidden=args.ffn_hidden,
        seq_len=args.seq_len,
        g=args.g,
        g_norm=args.g_norm,
        g_head=args.g_head,
        embed_scale=args.embed_scale,
        act=args.act,
        head_bias=bool(args.head_bias),
        seed=args.seed,
    )
    net.to_device("cuda")
    net.set_tf32(bool(args.tf32))
    net.set_lowrank_cov(bool(args.lowrank_cov))
    net.set_attn_cfsoftmax(bool(args.attn_cfsoftmax))
    net.train()
    updater = OutputUpdater("cuda")

    n_tok = args.batch_size * args.seq_len
    rows = np.arange(n_tok)
    empty_var = np.array([], dtype=np.float32)

    print(
        f"[{args.tag}] SCALABLE-TAGI GPT-2 L={args.num_layers} H={args.num_heads} D={args.embed_dim} "
        f"FFN={args.ffn_hidden} B={args.batch_size} T={args.seq_len} g={args.g} eta={args.eta} "
        f"kappa0={args.eta/args.g:.4f} calib={args.calib_steps} retract={args.retract} "
        f"rank1={args.exact_rank1} lowrank={args.lowrank_cov} attn_mm={args.attn_cfsoftmax}",
        flush=True,
    )

    hist = []
    best_ce = float("inf")
    t0 = time.time()

    for step in range(args.steps + 1):
        if step % args.eval_every == 0:
            ev = eval_lm(net, val_data, args.batch_size, args.seq_len, args.eval_iters)
            qk = max_causal_var_qk(net)
            ev["step"] = step
            ev["qk_max"] = qk
            hist.append(ev)
            print(
                f"[{args.tag}] step {step:6d} | VAL ce {ev['ce']:.4f} ppl {ev['ppl']:.1f} "
                f"err {ev['err1']*100:.2f}% ece {ev['ece']:.4f} brier {ev['brier']:.4f} "
                f"psum {ev['prob_sum']:.4f} QKmax {qk:.3g}",
                flush=True,
            )
            if step > 0 and ev["ce"] < best_ce:
                best_ce = ev["ce"]
                net.save(os.path.join(args.out_dir, f"{args.tag}_best.bin"))

        if args.sample_every > 0 and step > 0 and step % args.sample_every == 0:
            t5, gr, sp = generate_sample(net, enc, args.prompt, args.batch_size, args.seq_len)
            print(f"[{args.tag}] SAMPLE@{step} prompt={args.prompt!r}", flush=True)
            print(f"  top5(p±std): {t5}", flush=True)
            print(f"  greedy: {gr!r}", flush=True)
            print(f"  top20 : {sp!r}", flush=True)

        if step == args.steps:
            break

        eta_t = eta_schedule(step, args.steps, args.eta, args.eta_sched, args.min_frac)
        x, y = get_batch(train_data, args.batch_size, args.seq_len)
        need_log = (step + 1) % args.log_every == 0
        if need_log:
            m_pred, _ = net(x)
        else:
            net._cpp_backend.forward(x, empty_var)

        updater.update_categorical(
            net.output_z_buffer,
            net.input_z_buffer,
            y,
            net.input_delta_z_buffer,
            tau=1.0,
            exact_rank1=bool(args.exact_rank1),
        )
        net.backward()
        st = net.step_scalable(
            eta=eta_t,
            g=args.g,
            head_prior_pull=0.0,
            calib_steps=args.calib_steps,
            retract=bool(args.retract),
        )

        if need_log:
            dt = time.time() - t0
            probs = m_pred.reshape(n_tok, VOCAB_SIZE)
            tr_ce = float(-np.mean(np.log(np.clip(probs[rows, y], 1e-12, 1.0))))
            qk = max_causal_var_qk(net)
            print(
                f"[{args.tag}] step {step+1:6d}/{args.steps} tr_ce {tr_ce:.4f} eta {eta_t:.4f} "
                f"q_bb {st[0]:.4f} b_bb [{st[2]:.2f},{st[1]:.2f}] bh {st[3]:.2f} be {st[4]:.2f} "
                f"b_rms {st[5]:.2f} QKmax {qk:.3g} {dt/(step+1)*1000:.1f}ms/it",
                flush=True,
            )

    net.save(os.path.join(args.out_dir, f"{args.tag}_final.bin"))
    wall_min = (time.time() - t0) / 60.0
    out_json = os.path.join(args.out_dir, f"{args.tag}.json")
    with open(out_json, "w") as f:
        json.dump({"args": vars(args), "wall_min": wall_min, "best_ce": best_ce, "hist": hist}, f, indent=2)
    print(f"[{args.tag}] DONE wall={wall_min:.2f}m best_ce={best_ce:.4f} -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
