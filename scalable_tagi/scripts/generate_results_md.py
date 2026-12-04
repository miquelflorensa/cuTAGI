#!/usr/bin/env python3
"""Programmatically generate scalable_tagi/RESULTS.md directly from the JSON summaries."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def pct(x):
    if x is None:
        return float("nan")
    return x * 100.0 if x <= 1.0001 else x


def fmt_bng(b):
    if not isinstance(b, dict):
        return str(b)
    return f"`[{b.get('mean', 0):.2f}, {b.get('med', 0):.2f}, {b.get('max', 0):.1f}]`"


def get_block(d, key="test_final"):
    s = d["summary"]
    if key in s and isinstance(s[key], dict):
        return s[key]
    if "id_uq" in s:
        return {"id_uq": s["id_uq"], "ood_uq": s.get("ood_uq", {}), "pruning_uq": s.get("pruning_uq", {})}
    return {}


def main():
    lines = []
    lines.append("# Scalable TAGI — Benchmark & Ablation Results\n")
    lines.append(
        "All vision metrics below are evaluated on **strictly raw, unscaled native Bayesian predictions** "
        "(no post-hoc Temperature Scaling) from the unified `feat/scalable-tagi` codebase. "
        "All source JSON summaries are archived in [`scalable_tagi/results/`](./results/).\n"
    )

    # ------------------------------------------------------------------
    # 1. 7-Row CIFAR-100 Component Ablation Table (45k / 5k / 10k)
    # ------------------------------------------------------------------
    lines.append("## 1. CIFAR-100 ResNet-18 Component Ablations (`45k / 5k / 10k` Leak-Free, 60 Epochs)\n")
    lines.append(
        "| Variant | Top-1 | Top-5 | NLL $\\downarrow$ | ECE $\\downarrow$ | MCE $\\downarrow$ | Brier $\\downarrow$ | "
        "`bng` `[mean,med,max]` | Fail AUROC (MSP / EpiVar) | Near OOD Ent (C10 / TinyIN) | Far OOD Ent (SVHN / MNIST) | Far OOD Eng (SVHN / MNIST) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    abl_order = [
        ("full", "**`full` (Scalable TAGI)**"),
        ("diagBN", "`diagBN` (`lowrank_cov=0`)"),
        ("noRetract", "`noRetract` (`retract=0`)"),
        ("noHeadPrior", "`noHeadPrior` (`head_prior=0`)"),
        ("diagCat", "`diagCat` (`exact_rank1=0`)"),
        ("noQ0", "`noQ0` (`calib_steps=0`)"),
        ("relu", "`relu` (vs. Mixture-ReLU)"),
    ]
    for slug, label in abl_order:
        p = RES / "ablations_c100" / f"C100_E60_val5k_{slug}.json"
        if not p.exists():
            continue
        d = json.load(open(p))
        s = d["summary"]
        blk = get_block(d, "test_final")
        idm = blk["id_uq"]
        fp = idm["failure_prediction"]
        ood = blk["ood_uq"]
        lines.append(
            f"| {label} | {pct(idm['top1']):.2f}% | {pct(idm['top5']):.2f}% | {idm['nll']:.4f} | "
            f"{idm['ece']:.4f} | {idm['mce']:.4f} | {idm['brier']:.4f} | {fmt_bng(s.get('final_bng'))} | "
            f"{fp['msp']['auroc']:.4f} / {fp['epivar']['auroc']:.4f} | "
            f"{ood['near:cifar10']['entropy']['auroc']:.4f} / {ood['near:tinyimagenet']['entropy']['auroc']:.4f} | "
            f"{ood['far:svhn']['entropy']['auroc']:.4f} / {ood['far:mnist']['entropy']['auroc']:.4f} | "
            f"{ood['far:svhn']['energy']['auroc']:.4f} / {ood['far:mnist']['energy']['auroc']:.4f} |"
        )
    lines.append("")

    # ------------------------------------------------------------------
    # 2. 200-Epoch Vision Benchmarks (Leak-Free 45k/5k/10k & Full 50k)
    # ------------------------------------------------------------------
    lines.append("## 2. ResNet-18 Vision Benchmarks (Seed 0, Raw Unscaled Test Evaluation)\n")
    lines.append(
        "| Run | Split | Epochs | Wall | Top-1 | Top-5 | NLL $\\downarrow$ | ECE $\\downarrow$ | MCE $\\downarrow$ | Brier $\\downarrow$ | "
        "`bng` | Fail AUROC (MSP / Epi) | AURC (MSP / Epi) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    vision_runs = [
        ("c10_val5k/C10_E200_val5k_s0.json", "test_final", "**CIFAR-10 (`final@200`)**", "45k/5k/10k", 200),
        ("c10_val5k/C10_E200_val5k_s0.json", "test_best_val", "CIFAR-10 (`best_val@181`)", "45k/5k/10k", 200),
        ("c10/C10_E200_scalable_g10_B128_eta003.json", "test_final", "CIFAR-10 (full train)", "50k/0/10k", 200),
        ("c100_val5k/C100_E200_val5k_s0.json", "test_final", "**CIFAR-100 (`final@200`)**", "45k/5k/10k", 200),
        ("c100_val5k/C100_E200_val5k_s0.json", "test_best_val", "CIFAR-100 (`best_val@198`)", "45k/5k/10k", 200),
        ("c100/C100_E200_scalable_g10_B128_eta003.json", "test_final", "CIFAR-100 (full train)", "50k/0/10k", 200),
        ("c100/C100_E60_scalable_g10_B128_eta003.json", "test_final", "CIFAR-100 (full train)", "50k/0/10k", 60),
    ]
    for rel, ck, label, split, ep in vision_runs:
        p = RES / rel
        if not p.exists():
            continue
        d = json.load(open(p))
        s = d["summary"]
        blk = get_block(d, ck)
        idm = blk["id_uq"]
        fp = idm["failure_prediction"]
        wall = f"{s['wall_min']:.1f}m" if ck == "test_final" else "—"
        bng = fmt_bng(s.get("final_bng")) if ck == "test_final" else "—"
        lines.append(
            f"| {label} | {split} | {ep} | {wall} | {pct(idm['top1']):.2f}% | {pct(idm['top5']):.2f}% | "
            f"{idm['nll']:.4f} | {idm['ece']:.4f} | {idm['mce']:.4f} | {idm['brier']:.4f} | {bng} | "
            f"{fp['msp']['auroc']:.4f} / {fp['epivar']['auroc']:.4f} | "
            f"{fp['msp']['aurc']:.4f} / {fp['epivar']['aurc']:.4f} |"
        )
    lines.append("")

    # ------------------------------------------------------------------
    # 3. Complete 4-Score OOD Detection Tables (AUROC / FPR@95)
    # ------------------------------------------------------------------
    lines.append("## 3. Out-of-Distribution Detection — All Four Scores (`AUROC` $\\uparrow$ / `FPR@95` $\\downarrow$)\n")
    for title, rel in [
        ("CIFAR-10 Leak-Free (`45k/5k/10k`, 200 ep, `test_final`)", "c10_val5k/C10_E200_val5k_s0.json"),
        ("CIFAR-100 Leak-Free (`45k/5k/10k`, 200 ep, `test_final`)", "c100_val5k/C100_E200_val5k_s0.json"),
        ("ImageNet-1k Verification (3 ep, `test_final`)", "in1k/IN1K_E3_scalable_g010_B128_eta001.json"),
    ]:
        p = RES / rel
        if not p.exists():
            continue
        d = json.load(open(p))
        ood = get_block(d, "test_final").get("ood_uq", {})
        lines.append(f"### {title}\n")
        lines.append("| OOD Dataset | MSP (`1 - max p`) | Entropy (`H[p]`) | EpiVar (`sum var_A`) | Energy (`-LSE(mu_Z)`) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for ds, om in ood.items():
            cols = [f"{om[k]['auroc']:.4f} / {om[k]['fpr95']:.4f}" for k in ["msp", "entropy", "epivar", "energy"]]
            lines.append(f"| `{ds}` | " + " | ".join(cols) + " |")
        lines.append("")

    # ------------------------------------------------------------------
    # 4. Bayesian Weight Pruning (Leak-Free 200-ep)
    # ------------------------------------------------------------------
    lines.append("## 4. Post-Hoc Bayesian Weight Pruning (`45k/5k/10k`, 200 ep, `test_final` Top-1)\n")
    for title, rel in [
        ("CIFAR-10 (`C10_E200_val5k_s0`)", "c10_val5k/C10_E200_val5k_s0.json"),
        ("CIFAR-100 (`C100_E200_val5k_s0`)", "c100_val5k/C100_E200_val5k_s0.json"),
    ]:
        p = RES / rel
        if not p.exists():
            continue
        d = json.load(open(p))
        pr = get_block(d, "test_final").get("pruning_uq", {})
        lines.append(f"### {title}\n")
        lines.append("| Scope : Criterion | 0% | 50% | 70% | 80% | 90% | 95% |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for k, v in pr.items():
            vals = [f"{pct(v[sp]['top1']):.2f}%" if sp in v else "—" for sp in ["0%", "50%", "70%", "80%", "90%", "95%"]]
            lines.append(f"| `{k}` | " + " | ".join(vals) + " |")
        lines.append("")

    # ------------------------------------------------------------------
    # 5. GPT-2 FineWeb-Edu (4L / 8H / 768D, V=50,257)
    # ------------------------------------------------------------------
    lines.append("## 5. GPT-2 Causal Language Modeling on FineWeb-Edu (`4L/8H/768D`, $V = 50{,}257$, `seq_len = 64`)\n")
    lines.append(
        "| Run | Steps | Wall | Val CE $\\downarrow$ | Val PPL $\\downarrow$ | Val Err1 | "
        "Val ECE $\\downarrow$ | Val Brier $\\downarrow$ | `prob_sum` | `qk_max` |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    gpt2_runs = [
        ("GPT2_100k_scalable_g05_eta001.json", "**`GPT2_100k_scalable` (cos $\\eta: 0.01\\to 0.001$)**", "100k"),
        ("GPT2_10k_scalable_g05_eta001.json", "`GPT2_10k_scalable` (const $\\eta=0.01$)", "10k"),
        ("GPT2_10k_val_noQ0.json", "`GPT2_10k_val_noQ0` (`calib_steps=0`)", "10k"),
        ("GPT2_10k_val_diagCat.json", "`GPT2_10k_val_diagCat` (`exact_rank1=0`)", "10k"),
    ]
    for fn, label, steps in gpt2_runs:
        p = RES / "gpt2" / fn
        if not p.exists():
            continue
        d = json.load(open(p))
        s = d.get("summary", d)
        h = d.get("hist", [])[-1]
        lines.append(
            f"| {label} | {steps} | {s['wall_min']:.1f}m | {h['ce']:.4f} | {h['ppl']:.2f} | "
            f"{h['err1']*100:.2f}% | {h['ece']:.4f} | {h['brier']:.4f} | {h['prob_sum']:.4f} | {h['qk_max']:.1f} |"
        )
    lines.append("")

    # ------------------------------------------------------------------
    # 6. ImageNet-1k ResNet-18 3-Epoch Verification
    # ------------------------------------------------------------------
    p_in = RES / "in1k" / "IN1K_E3_scalable_g010_B128_eta001.json"
    if p_in.exists():
        d = json.load(open(p_in))
        s = d["summary"]
        idm = get_block(d, "test_final")["id_uq"]
        fp = idm["failure_prediction"]
        lines.append("## 6. ImageNet-1k ResNet-18 Verification (`IN1K_E3_scalable_g010_B128_eta001`)\n")
        s80 = fp["msp"].get("sel_acc@80", fp["msp"].get("sel_acc_80"))
        lines.append(
            f"- **Runtime:** `{s['wall_min']:.1f}` min total (`53.2` min/epoch on single RTX 5090, `0.319 s/it`, `ckpt_every=1`, resumable)\n"
            f"- **50k Val/Test (`final@ep3`, raw unscaled):** **Top-1 `{pct(idm['top1']):.2f}%`**, "
            f"**Top-5 `{pct(idm['top5']):.2f}%`**, **NLL `{idm['nll']:.4f}`**, **ECE `{idm['ece']:.4f}`**, "
            f"**MCE `{idm['mce']:.4f}`**, **Brier `{idm['brier']:.4f}`**, `bng` {fmt_bng(s.get('final_bng'))}\n"
            f"- **Failure Prediction:** MSP AUROC `{fp['msp']['auroc']:.4f}` (SelAcc@80 `{pct(s80):.2f}%`), "
            f"Entropy AUROC `{fp['entropy']['auroc']:.4f}`\n"
        )
        lines.append("| Epoch | Train Err1 | Train CE | `bng` `[mean,med,max]` | Epoch Time |")
        lines.append("| :---: | :---: | :---: | :---: | :---: |")
        for h in d.get("hist", []):
            lines.append(
                f"| {h['epoch']} | {h['tr_err']:.2f}% | {h['tr_ce']:.4f} | {fmt_bng(h.get('bng'))} | {h['ep_sec']/60:.1f}m |"
            )
        lines.append("")

    out_path = ROOT / "RESULTS.md"
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
