"""Unified Cap-Free TAGI + Exact Low-Rank Normalization training & evaluation harness.

Zero backprop, zero HRC tree, zero momentum, minimal hyperparameters:
  1. Analytical KL damping (alpha*) + equal per-parameter KL (layer_alpha_mode=1, p=0.5, clip=5)
  2. Shifted ClosedFormSoftmax + GPU-native Exact Categorical Laplace-EP (temperature tau)
  3. Exact Diagonal-plus-Rank-2 BatchNorm2d (toggleable via --lowrank_norm 0/1 for ablation)
  4. Dimensionless prior decay (wd = wd_total / N_steps, cosine to 0) + cosine step_scale
  5. Fast numpy EMA & tail SWA with fast BN recalibration + full probabilistic evaluation
"""

import argparse
import json
import math
import os
import time
from typing import Dict

import numpy as np
import torch

from capfree_vision.data import build_loaders
from capfree_vision.metrics import evaluate_model
from capfree_vision.models import build_resnet18


def schedule(kind: str, t: float, v0: float, v1: float, warm: float = 0.0) -> float:
    t = min(max(t, 0.0), 1.0)
    if warm > 0.0 and t < warm:
        return v0 * (t / warm)
    if kind == "const":
        return v0
    if kind == "cos":
        return v1 + (v0 - v1) * 0.5 * (1.0 + math.cos(math.pi * t))
    if kind == "lin":
        return v0 + (v1 - v0) * t
    if kind.startswith("hold@"):
        h = float(kind.split("@")[1])
        if t < h:
            return v0
        s = (t - h) / max(1e-12, 1.0 - h)
        return v1 + (v0 - v1) * 0.5 * (1.0 + math.cos(math.pi * s))
    raise ValueError(f"Unknown schedule: {kind}")


class MeanAvg:
    """Fast numpy EMA (decay > 0) or uniform SWA (decay == 0) of parameter means."""

    def __init__(self, decay: float):
        self.decay = decay
        self.n = 0
        self.avg = None

    def add(self, sd: Dict):
        self.n += 1
        if self.avg is None:
            self.avg = {k: [v[0].copy(), v[2].copy()] for k, v in sd.items()}
            return
        eff_d = min(self.decay, (1.0 + self.n) / (10.0 + self.n)) if self.decay > 0.0 else 0.0
        a = (1.0 - eff_d) if self.decay > 0.0 else (1.0 / self.n)
        for k, v in sd.items():
            self.avg[k][0] += a * (v[0] - self.avg[k][0])
            self.avg[k][1] += a * (v[2] - self.avg[k][1])

    def state_with_live_vars(self, live_sd: Dict) -> Dict:
        return {k: (self.avg[k][0], v[1], self.avg[k][1], v[3]) for k, v in live_sd.items()}


def recalibrate_bn(net, recal_loader, n_batches: int) -> None:
    if n_batches <= 0:
        return
    net.train()
    for i, (x, _) in enumerate(recal_loader):
        if i >= n_batches:
            break
        net.forward_recalibrate_bn(x)


def collect_health(net) -> Dict[str, float]:
    sd = net.state_dict_arrays()
    conv_vars, bn_gammas = [], []
    head_norm, head_var = 0.0, 0.0
    for k in sorted(sd.keys()):
        mw, vw, mb, vb = sd[k]
        if "BatchNorm" in k and len(mw) > 0:
            bn_gammas.append(np.abs(mw))
        elif "Linear" in k and len(mw) > 0:
            head_norm = float(np.linalg.norm(mw))
            head_var = float(np.median(vw))
        elif "Conv2d" in k and len(vw) > 0:
            conv_vars.append(float(np.median(vw)))
    bn1 = float(np.mean(bn_gammas[0])) if bn_gammas else 0.0
    bn_med = float(np.median([float(np.mean(g)) for g in bn_gammas])) if bn_gammas else 0.0
    bn_max = float(max(float(np.max(g)) for g in bn_gammas)) if bn_gammas else 0.0
    return {
        "c1_var": conv_vars[0] if conv_vars else 0.0,
        "c_last_var": conv_vars[-1] if conv_vars else 0.0,
        "head_norm": head_norm,
        "head_var": head_var,
        "bn1_g": bn1,
        "bn_med_g": bn_med,
        "bn_max_g": bn_max,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--dataset", type=str, default="cifar100",
                   choices=["cifar10", "cifar100", "tinyimagenet", "imagenet"])
    p.add_argument("--data_root", type=str, default="/home/mf/data")
    p.add_argument("--out_dir", type=str, default="/home/mf/cap-free/runs_clean")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--val_batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=-1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gain", type=float, default=0.1)
    p.add_argument("--bn_gain", type=float, default=-1.0)
    p.add_argument("--head_gain", type=float, default=-1.0)
    p.add_argument("--layout", type=str, default="s1sp", choices=["s1sp", "std"])
    p.add_argument("--act", type=str, default="mixture_relu", choices=["mixture_relu", "relu"])
    p.add_argument("--lowrank_norm", type=int, default=1)
    p.add_argument("--tf32", type=int, default=1)
    # Cap-Free + Cat-EP core knobs
    p.add_argument("--tau", type=float, default=0.10)
    p.add_argument("--tau_final", type=float, default=-1.0)
    p.add_argument("--tau_sched", type=str, default="hold@0.75")
    p.add_argument("--step_scale", type=float, default=1.0)
    p.add_argument("--step_final", type=float, default=0.0)
    p.add_argument("--step_sched", type=str, default="cos")
    p.add_argument("--step_warm", type=float, default=0.0)
    p.add_argument("--wd_total", type=float, default=2.3)
    p.add_argument("--wd_sched", type=str, default="cos")
    p.add_argument("--wd_bn_mult", type=float, default=0.0)
    p.add_argument("--layer_alpha_mode", type=int, default=1)
    p.add_argument("--layer_alpha_p", type=float, default=0.5)
    p.add_argument("--layer_alpha_clip", type=float, default=5.0)
    p.add_argument("--head_alpha_cap", type=float, default=1.0, help="Exact Newton head cap (<=0 disables)")
    p.add_argument("--head_prior_frac", type=float, default=0.0, help="Exact Gaussian head prior natural gradient (-1 = auto B/N = 1/steps_per_epoch)")
    p.add_argument("--prec_forget_head", type=float, default=-1.0)
    p.add_argument("--prec_temp_head", type=float, default=-1.0)
    p.add_argument("--proj_every", type=int, default=0)
    p.add_argument("--proj_mode", type=int, default=2)
    # Averaging & evaluation
    p.add_argument("--ema", type=float, default=0.99)
    p.add_argument("--ema_every", type=int, default=10)
    p.add_argument("--swa_start", type=float, default=0.70)
    p.add_argument("--swa_every", type=int, default=10)
    p.add_argument("--recal_batches", type=int, default=50)
    p.add_argument("--avg_eval_every", type=int, default=10)
    p.add_argument("--save_every", type=int, default=0)
    p.add_argument("--log_every", type=int, default=0, help="Print intra-epoch progress every N batches (0=off)")
    p.add_argument("--resume", type=str, default="", help="Checkpoint .bin path to resume from")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_loader, recal_loader, val_loader, num_classes = build_loaders(
        args.dataset, batch_size=args.batch_size, val_batch_size=args.val_batch_size,
        data_root=args.data_root, num_workers=args.num_workers, seed=args.seed,
    )
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    wd0 = (args.wd_total / max(total_steps, 1)) if args.wd_total > 0 else 0.0
    tau_final = args.tau if args.tau_final < 0 else args.tau_final

    net = build_resnet18(
        args.dataset, num_classes=num_classes, gain=args.gain,
        bn_gain=args.bn_gain, head_gain=args.head_gain, act=args.act, head="cfsoftmax",
        layout=args.layout, seed=args.seed,
    )
    net.to_device("cuda")
    if args.resume:
        net.load(args.resume)
        net.params_to_device()
        print(f"[{args.tag}] Resumed weights/vars from {args.resume}", flush=True)
    net.set_tf32(bool(args.tf32))
    net.set_lowrank_norm(bool(args.lowrank_norm))

    net.batch_update = "capfree"
    net.capfree_obs_mode = "categorical"
    net.capfree_layer_alpha_mode = args.layer_alpha_mode
    net.capfree_layer_alpha_p = args.layer_alpha_p
    net.capfree_layer_alpha_clip = args.layer_alpha_clip
    hp_val = (1.0 / max(steps_per_epoch, 1)) if args.head_prior_frac < 0 else args.head_prior_frac
    net.capfree_head_alpha_cap = args.head_alpha_cap
    net.capfree_head_prior_frac = hp_val
    net.capfree_prec_forget_head = args.prec_forget_head
    net.capfree_prec_temp_head = args.prec_temp_head

    ema_avg = MeanAvg(args.ema) if args.ema > 0 else None
    swa_avg = MeanAvg(0.0) if args.swa_start < 1.0 else None

    print(
        f"[{args.tag}] dataset={args.dataset} C={num_classes} ep={args.epochs} "
        f"B={args.batch_size} steps/ep={steps_per_epoch} total={total_steps} "
        f"lowrank={args.lowrank_norm} tf32={args.tf32} act={args.act} "
        f"tau={args.tau}->{tau_final} wd0={wd0:.3e} ({args.wd_total}/N) "
        f"step={args.step_sched} la=({args.layer_alpha_mode},{args.layer_alpha_p},{args.layer_alpha_clip}) "
        f"proj={args.proj_every}/{args.proj_mode} hac={args.head_alpha_cap} hpf={hp_val:.5f}",
        flush=True,
    )

    hist = []
    best_top1 = 0.0
    best_ep = 0
    gstep = 0
    t_start = time.time()

    for epoch in range(args.epochs):
        t0 = time.time()
        net.train()
        tr_errs, tr_ces, alphas = [], [], []
        la_wmin, la_wmax = 1.0, 1.0

        for x, y in train_loader:
            frac = gstep / max(total_steps - 1, 1)
            net.capfree_step_scale = schedule(args.step_sched, frac, args.step_scale, args.step_final, warm=args.step_warm)
            wd_cur = schedule(args.wd_sched, frac, wd0, 0.0) if wd0 > 0 else 0.0
            net.capfree_wd = wd_cur
            net.capfree_wd_bn = args.wd_bn_mult * wd_cur
            tau_cur = schedule(args.tau_sched, frac, args.tau, tau_final)

            net.forward_only(x)
            ce, err, _ = net.categorical_metrics(y)
            net.capfree_update_categorical(y, tau=tau_cur)

            tr_ces.append(ce)
            tr_errs.append(err)
            st = net.capfree_stats
            alphas.append(st.get("alpha", 0.0))
            la_wmin = st.get("la_wmin", 1.0)
            la_wmax = st.get("la_wmax", 1.0)
            gstep += 1

            if args.proj_every > 0 and (gstep % args.proj_every == 0):
                net.capfree_norm_project(args.proj_mode)

            if args.log_every > 0 and (len(tr_errs) % args.log_every == 0):
                k_it = len(tr_errs)
                w_n = min(args.log_every, k_it)
                dt_it = (time.time() - t0) / k_it
                print(
                    f"[{args.tag}]   ep {epoch + 1:3d} it {k_it:5d}/{steps_per_epoch} "
                    f"tr_err {100*float(np.mean(tr_errs[-w_n:])):5.2f}% ce {float(np.mean(tr_ces[-w_n:])):.3f} "
                    f"a {float(np.median(alphas[-w_n:])):.3f} sc {float(net.capfree_step_scale):.2f} "
                    f"la [{la_wmin:.2f},{la_wmax:.2f}] {dt_it:.3f}s/it",
                    flush=True,
                )

            need_ema = ema_avg is not None and (gstep % args.ema_every == 0)
            need_swa = swa_avg is not None and (frac >= args.swa_start) and (gstep % args.swa_every == 0)
            if need_ema or need_swa:
                sd_snap = net.state_dict_arrays()
                if need_ema:
                    ema_avg.add(sd_snap)
                if need_swa:
                    swa_avg.add(sd_snap)

        dt_train = time.time() - t0
        # Live recalibrated evaluation
        recalibrate_bn(net, recal_loader, args.recal_batches)
        ev_live = evaluate_model(net, val_loader, num_classes)
        health = collect_health(net)

        rec = {
            "epoch": epoch + 1,
            "train_err": float(np.mean(tr_errs)),
            "train_ce": float(np.mean(tr_ces)),
            "alpha": float(np.median(alphas)),
            "scale": float(net.capfree_step_scale),
            "wd": float(net.capfree_wd),
            "tau": float(tau_cur),
            "la_wmin": float(la_wmin),
            "la_wmax": float(la_wmax),
            "dt_s": float(dt_train),
            "live": ev_live,
            "health": health,
        }

        msg = (
            f"[{args.tag}] ep {epoch + 1:3d}/{args.epochs} "
            f"tr_err {100*rec['train_err']:5.2f}% ce {rec['train_ce']:.3f} | "
            f"LIVE top1 {100*ev_live['top1']:5.2f}% top5 {100*ev_live['top5']:5.2f}% "
            f"nll {ev_live['nll']:.4f} ece {ev_live['ece']:.4f} brier {ev_live['brier']:.4f} | "
            f"a {rec['alpha']:.3f} sc {rec['scale']:.2f} la [{la_wmin:.2f},{la_wmax:.2f}] "
            f"bng [{health['bn1_g']:.2f},{health['bn_med_g']:.2f},{health['bn_max_g']:.1f}] "
            f"hW {health['head_norm']:.2f} {dt_train:4.1f}s"
        )

        # Evaluate EMA / SWA periodically and on final epochs
        do_avg_eval = ((epoch + 1) % args.avg_eval_every == 0) or (epoch + 1 >= args.epochs - 4) or (epoch + 1 == args.epochs)
        if do_avg_eval and ((ema_avg is not None and ema_avg.n > 0) or (swa_avg is not None and swa_avg.n > 0)):
            live_sd = net.state_dict_arrays()
            for name, avg in (("ema", ema_avg), ("swa", swa_avg)):
                if avg is not None and avg.n > 0:
                    net.load_state_dict_arrays(avg.state_with_live_vars(live_sd))
                    recalibrate_bn(net, recal_loader, args.recal_batches)
                    ev_a = evaluate_model(net, val_loader, num_classes)
                    rec[name] = ev_a
                    rec[f"{name}_n"] = avg.n
                    msg += (
                        f" | {name.upper()}({avg.n}) {100*ev_a['top1']:5.2f}% "
                        f"nll {ev_a['nll']:.4f} ece {ev_a['ece']:.4f}"
                    )
                    if epoch + 1 == args.epochs:
                        net.save(os.path.join(args.out_dir, f"{args.tag}_{name}_final.bin"))
            net.load_state_dict_arrays(live_sd)

        cand = max([ev_live["top1"]] + [rec[k]["top1"] for k in ("ema", "swa") if k in rec])
        if cand > best_top1:
            best_top1 = cand
            best_ep = epoch + 1

        print(msg, flush=True)
        hist.append(rec)

        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            net.save(os.path.join(args.out_dir, f"{args.tag}_ep{epoch + 1}.bin"))

        # Incremental JSON save so partial progress is never lost
        summary = {
            "tag": args.tag,
            "dataset": args.dataset,
            "best_top1": best_top1,
            "best_epoch": best_ep,
            "final_live": hist[-1]["live"],
            "final_ema": hist[-1].get("ema"),
            "final_swa": hist[-1].get("swa"),
            "wall_min": (time.time() - t_start) / 60.0,
            "args": vars(args),
        }
        with open(os.path.join(args.out_dir, f"{args.tag}.json"), "w") as f:
            json.dump({"summary": summary, "hist": hist}, f, indent=2)

    net.save(os.path.join(args.out_dir, f"{args.tag}_live_final.bin"))
    print(f"[{args.tag}] DONE best_top1={100*best_top1:.2f}% (ep {best_ep}) wall={(time.time()-t_start)/60.0:.2f}m", flush=True)


if __name__ == "__main__":
    main()
