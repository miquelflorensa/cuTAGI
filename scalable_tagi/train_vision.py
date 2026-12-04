"""Clean 1-to-1 Scalable TAGI Vision training harness (CIFAR-10/100, TinyImageNet, ImageNet-1k).

Leak-free evaluation protocol:
  - Default stratified validation split (--val_split 5000 on CIFAR-10/100) carved from train set
  - Per-epoch monitoring and _best checkpoint selection use ONLY the validation split
  - Official test set is evaluated ONCE at the end on both _final and val-selected _best
  - Strictly raw, unscaled native Bayesian predictions (no temperature scaling)
"""

import argparse
import json
import math
import os
import time
from typing import Dict

import numpy as np
import pytagi
from pytagi.nn import OutputUpdater

from scalable_tagi.data import build_loaders, build_ood_loaders
from scalable_tagi.metrics import evaluate_bayesian_pruning, evaluate_id, evaluate_ood
from scalable_tagi.models import build_resnet18


def eta_schedule(sched: str, frac: float, eta0: float, eta_final: float = 0.0) -> float:
    frac = min(max(frac, 0.0), 1.0)
    if sched == "const":
        return eta0
    if sched == "cos":
        return eta_final + 0.5 * (eta0 - eta_final) * (1.0 + math.cos(math.pi * frac))
    if sched.startswith("hold@"):
        hold_frac = float(sched.split("@")[1])
        if frac <= hold_frac:
            return eta0
        p = (frac - hold_frac) / max(1.0 - hold_frac, 1e-12)
        return eta_final + 0.5 * (eta0 - eta_final) * (1.0 + math.cos(math.pi * p))
    raise ValueError(f"Unknown eta schedule: {sched}")


def bn_gamma_stats(net) -> Dict[str, float]:
    sd = net.state_dict()
    gammas = [np.abs(np.asarray(sd[k][0], dtype=np.float64)) for k in sd if "BatchNorm" in k]
    if not gammas:
        return {"mean": 0.0, "med": 0.0, "max": 0.0}
    g_all = np.concatenate(gammas)
    return {"mean": float(g_all.mean()), "med": float(np.median(g_all)), "max": float(g_all.max())}


def save_checkpoint(net, path_prefix: str, epoch: int, best_val_top1: float, hist: list, args: dict) -> None:
    net.save(f"{path_prefix}.bin")
    q0_sums, q0_cnt, head_v0 = net.get_scalable_state()
    meta = {
        "epoch": epoch,
        "best_val_top1": best_val_top1,
        "scalable_state": {
            "q0_sums": [float(v) for v in q0_sums],
            "q0_count": int(q0_cnt),
            "head_var_w0": float(head_v0),
        },
        "args": args,
        "hist": hist,
    }
    with open(f"{path_prefix}.meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def run_test_uq(tag: str, label: str, net, test_loader, num_classes: int, args) -> Dict:
    id_uq, id_pred = evaluate_id(net, test_loader, num_classes, full_uq=True)
    ood_loaders = build_ood_loaders(args.dataset, val_batch_size=args.val_batch_size, data_root=args.data_root)
    ood_uq = evaluate_ood(id_pred, net, ood_loaders, num_classes) if ood_loaders else {}
    pruning_uq = (
        {}
        if args.skip_pruning or args.dataset == "imagenet"
        else evaluate_bayesian_pruning(net, test_loader, num_classes, seed=args.seed)
    )
    print(
        f"[{tag}] TEST ({label}) | Top1={id_uq['top1']*100:.2f}% Top5={id_uq['top5']*100:.2f}% "
        f"NLL={id_uq['nll']:.4f} ECE={id_uq['ece']:.4f} MCE={id_uq['mce']:.4f} Brier={id_uq['brier']:.4f}",
        flush=True,
    )
    for ood_name, scores_d in ood_uq.items():
        msp, ent, epi, eng = scores_d["msp"], scores_d["entropy"], scores_d["epivar"], scores_d["energy"]
        print(
            f"[{tag}] OOD ({label}) {ood_name:18s} | AUROC(msp/ent/epi/eng)="
            f"{msp['auroc']:.4f}/{ent['auroc']:.4f}/{epi['auroc']:.4f}/{eng['auroc']:.4f} | "
            f"FPR95={msp['fpr95']:.4f}/{ent['fpr95']:.4f}/{epi['fpr95']:.4f}/{eng['fpr95']:.4f}",
            flush=True,
        )
    return {"id_uq": id_uq, "ood_uq": ood_uq, "pruning_uq": pruning_uq}


def main():
    p = argparse.ArgumentParser(description="Scalable TAGI Vision Training (Leak-Free)")
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--dataset", choices=["cifar10", "cifar100", "tinyimagenet", "imagenet"], required=True)
    p.add_argument("--data_root", type=str, default="/home/mf/data")
    p.add_argument("--out_dir", type=str, default="/home/mf/cap-free/runs_scalable")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--val_batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=-1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val_split", type=int, default=-1, help="Stratified val size from train (-1 => 5000 for CIFAR, 0 for ImageNet)")
    p.add_argument("--val_split_seed", type=int, default=42)

    # Core physical quantities (g, eta(t)) + normalization/head prior scales
    p.add_argument("--g", type=float, default=1.0, help="Backbone prior uncertainty scale g")
    p.add_argument("--g_norm", type=float, default=0.1, help="BatchNorm prior scale g_gamma")
    p.add_argument("--g_head", type=float, default=1.0, help="Output head prior scale g^(O)")
    p.add_argument("--eta", type=float, default=0.03, help="Angular step budget eta0 (rad/step)")
    p.add_argument("--eta_final", type=float, default=0.0)
    p.add_argument("--eta_sched", type=str, default="hold@0.65", help="const | cos | hold@0.65")

    # Architecture & clean ablation toggles (defaults = locked Scalable TAGI)
    p.add_argument("--act", choices=["mixture_relu", "relu"], default="mixture_relu")
    p.add_argument("--lowrank_cov", type=int, default=1)
    p.add_argument("--exact_rank1", type=int, default=1)
    p.add_argument("--retract", type=int, default=1)
    p.add_argument("--calib_steps", type=int, default=10)
    p.add_argument("--head_prior", type=int, default=1, help="1 = exact B/N Gaussian prior pull, 0 = off")
    p.add_argument("--tf32", type=int, default=1)

    # Checkpointing, logging, and final test evaluation
    p.add_argument("--log_every", type=int, default=0)
    p.add_argument("--ckpt_every", type=int, default=0)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--run_full_uq", type=int, default=1)
    p.add_argument("--skip_pruning", type=int, default=0)
    args = p.parse_args()

    if args.val_split < 0:
        args.val_split = 5000 if args.dataset in ("cifar10", "cifar100") else 0

    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(args.seed)
    pytagi.manual_seed(args.seed)

    train_loader, val_loader, test_loader, num_classes, n_train = build_loaders(
        args.dataset,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        data_root=args.data_root,
        num_workers=args.num_workers,
        seed=args.seed,
        val_split=args.val_split,
        val_split_seed=args.val_split_seed,
    )
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    head_prior_pull = (float(args.batch_size) / float(n_train)) if args.head_prior else 0.0

    net = build_resnet18(
        args.dataset,
        num_classes,
        g=args.g,
        g_norm=args.g_norm,
        g_head=args.g_head,
        act=args.act,
        head="mm_softmax",
        seed=args.seed,
    )
    net.to_device("cuda")
    net.set_tf32(bool(args.tf32))
    net.set_lowrank_cov(bool(args.lowrank_cov))
    updater = OutputUpdater("cuda")

    start_epoch = 1
    best_val_top1 = 0.0
    best_val_epoch = 0
    hist = []

    if args.resume:
        with open(f"{args.resume}.meta.json") as f:
            meta = json.load(f)
        x0, _ = next(iter(val_loader or test_loader))
        net.eval()
        net(x0.ravel())
        net.load(f"{args.resume}.bin")
        net.params_to_device()
        ss = meta["scalable_state"]
        net.set_scalable_state(ss["q0_sums"], ss["q0_count"], ss["head_var_w0"])
        start_epoch = int(meta["epoch"]) + 1
        best_val_top1 = float(meta.get("best_val_top1", 0.0))
        hist = list(meta.get("hist", []))
        print(f"[{args.tag}] Resumed from {args.resume} at epoch {start_epoch}", flush=True)

    print(
        f"[{args.tag}] SCALABLE-TAGI ds={args.dataset} n_train={n_train} val_split={args.val_split} "
        f"ep={args.epochs} B={args.batch_size} g={args.g} g_norm={args.g_norm} g_head={args.g_head} "
        f"eta={args.eta} ({args.eta_sched}) kappa0={args.eta/args.g:.4f} act={args.act} "
        f"lowrank={args.lowrank_cov} rank1={args.exact_rank1} retract={args.retract} "
        f"calib={args.calib_steps} head_pull={head_prior_pull:.6f} tf32={args.tf32}",
        flush=True,
    )

    t_start = time.time()
    empty_var = np.array([], dtype=np.float32)

    for epoch in range(start_epoch, args.epochs + 1):
        net.train()
        ep_t0 = time.time()
        tr_correct = 0
        tr_total = 0
        tr_ce_sum = 0.0
        last_st = (0.0,) * 6

        for step_in_ep, (x, y) in enumerate(train_loader):
            global_step = (epoch - 1) * steps_per_epoch + step_in_ep
            frac = float(global_step) / float(max(total_steps - 1, 1))
            eta_t = eta_schedule(args.eta_sched, frac, args.eta, args.eta_final)

            need_train_metrics = (args.log_every > 0 and (step_in_ep + 1) % args.log_every == 0) or (
                step_in_ep == steps_per_epoch - 1
            )
            if need_train_metrics or args.dataset != "imagenet":
                mu_a, _ = net(x.ravel())
                probs = np.asarray(mu_a[: len(y) * num_classes], dtype=np.float32).reshape(len(y), num_classes)
                tr_correct += int((probs.argmax(axis=1) == y).sum())
                tr_total += len(y)
                tr_ce_sum += float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)).sum())
            else:
                net._cpp_backend.forward(x.ravel(), empty_var)

            updater.update_categorical(
                net.output_z_buffer,
                net.input_z_buffer,
                y,
                net.input_delta_z_buffer,
                tau=1.0,
                exact_rank1=bool(args.exact_rank1),
            )
            net.backward()
            last_st = net.step_scalable(
                eta=eta_t,
                g=args.g,
                head_prior_pull=head_prior_pull,
                calib_steps=args.calib_steps,
                retract=bool(args.retract),
            )

            if args.log_every > 0 and (step_in_ep + 1) % args.log_every == 0:
                dt_it = (time.time() - ep_t0) / (step_in_ep + 1)
                tr_err = 100.0 * (1.0 - tr_correct / max(tr_total, 1))
                tr_ce = tr_ce_sum / max(tr_total, 1)
                print(
                    f"[{args.tag}] ep {epoch:03d} it {step_in_ep+1:4d}/{steps_per_epoch} "
                    f"tr_err {tr_err:5.2f}% ce {tr_ce:.3f} eta {eta_t:.4f} "
                    f"q_bb {last_st[0]:.4f} b_bb [{last_st[2]:.2f},{last_st[1]:.2f}] "
                    f"bh {last_st[3]:.2f} b_bn {last_st[5]:.2f} {dt_it:.3f}s/it",
                    flush=True,
                )

        bng = bn_gamma_stats(net)
        ep_sec = time.time() - ep_t0
        tr_err = 100.0 * (1.0 - tr_correct / max(tr_total, 1)) if tr_total > 0 else float("nan")
        tr_ce = tr_ce_sum / max(tr_total, 1) if tr_total > 0 else float("nan")

        if val_loader is not None:
            ev = evaluate_id(net, val_loader, num_classes, full_uq=False)
            row = {
                "epoch": epoch,
                "eta": float(eta_t),
                "tr_err": float(tr_err),
                "tr_ce": float(tr_ce),
                "val": ev,
                "bng": bng,
                "step_stats": [float(v) for v in last_st],
                "ep_sec": float(ep_sec),
            }
            hist.append(row)
            print(
                f"[{args.tag}] ep {epoch:03d}/{args.epochs:03d} [VAL] | "
                f"top1 {ev['top1']*100:5.2f}% top5 {ev['top5']*100:5.2f}% "
                f"nll {ev['nll']:.4f} ece {ev['ece']:.4f} mce {ev['mce']:.4f} brier {ev['brier']:.4f} "
                f"errAUROC(msp/epi) {ev['err_auroc_msp']:.4f}/{ev['err_auroc_epivar']:.4f} "
                f"bng [{bng['mean']:.2f},{bng['med']:.2f},{bng['max']:.1f}] "
                f"eta {eta_t:.4f} ({ep_sec:.1f}s)",
                flush=True,
            )
            if ev["top1"] > best_val_top1:
                best_val_top1 = ev["top1"]
                best_val_epoch = epoch
                save_checkpoint(net, os.path.join(args.out_dir, f"{args.tag}_best_val"), epoch, best_val_top1, hist, vars(args))
        else:
            row = {
                "epoch": epoch,
                "eta": float(eta_t),
                "tr_err": float(tr_err),
                "tr_ce": float(tr_ce),
                "bng": bng,
                "step_stats": [float(v) for v in last_st],
                "ep_sec": float(ep_sec),
            }
            hist.append(row)
            print(
                f"[{args.tag}] ep {epoch:03d}/{args.epochs:03d} [TRAIN] | "
                f"tr_err {tr_err:5.2f}% tr_ce {tr_ce:.4f} "
                f"bng [{bng['mean']:.2f},{bng['med']:.2f},{bng['max']:.1f}] "
                f"eta {eta_t:.4f} ({ep_sec:.1f}s)",
                flush=True,
            )

        if args.ckpt_every > 0 and epoch % args.ckpt_every == 0:
            save_checkpoint(net, os.path.join(args.out_dir, f"{args.tag}_latest"), epoch, best_val_top1, hist, vars(args))

    final_prefix = os.path.join(args.out_dir, f"{args.tag}_final")
    save_checkpoint(net, final_prefix, args.epochs, best_val_top1, hist, vars(args))
    wall_min = (time.time() - t_start) / 60.0

    summary = {
        "tag": args.tag,
        "dataset": args.dataset,
        "n_train": n_train,
        "val_split": args.val_split,
        "wall_min": wall_min,
        "best_val_top1": best_val_top1,
        "best_val_epoch": best_val_epoch,
        "final_bng": bn_gamma_stats(net),
        "args": vars(args),
    }

    if args.run_full_uq:
        # 1) Untouched test-set evaluation on final epoch
        summary["test_final"] = run_test_uq(args.tag, f"final@ep{args.epochs}", net, test_loader, num_classes, args)

        # 2) Untouched test-set evaluation on validation-selected best epoch (if distinct)
        best_prefix = os.path.join(args.out_dir, f"{args.tag}_best_val")
        if val_loader is not None and best_val_epoch > 0 and best_val_epoch != args.epochs and os.path.isfile(f"{best_prefix}.bin"):
            net.load(f"{best_prefix}.bin")
            net.params_to_device()
            summary["test_best_val"] = run_test_uq(args.tag, f"best_val@ep{best_val_epoch}", net, test_loader, num_classes, args)

    out_json = os.path.join(args.out_dir, f"{args.tag}.json")
    with open(out_json, "w") as f:
        json.dump({"summary": summary, "hist": hist}, f, indent=2)
    print(f"[{args.tag}] DONE wall={wall_min:.2f}m -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
