"""Standalone comprehensive Bayesian UQ evaluator (raw unscaled predictions on test set)."""

import argparse
import json

from scalable_tagi.data import build_loaders, build_ood_loaders
from scalable_tagi.metrics import evaluate_bayesian_pruning, evaluate_id, evaluate_ood
from scalable_tagi.models import build_resnet18


def main():
    p = argparse.ArgumentParser(description="Scalable TAGI Full UQ Evaluator")
    p.add_argument("--ckpt", type=str, required=True, help="Checkpoint prefix (loads <ckpt>.bin and <ckpt>.meta.json)")
    p.add_argument("--data_root", type=str, default="/home/mf/data")
    p.add_argument("--val_batch_size", type=int, default=256)
    p.add_argument("--out_json", type=str, default="")
    p.add_argument("--skip_pruning", type=int, default=0)
    args = p.parse_args()

    with open(f"{args.ckpt}.meta.json") as f:
        meta = json.load(f)
    cargs = meta["args"]
    ds = cargs["dataset"]

    _, _, test_loader, num_classes, _ = build_loaders(
        ds, batch_size=args.val_batch_size, val_batch_size=args.val_batch_size,
        data_root=args.data_root, val_split=0,
    )
    net = build_resnet18(
        ds,
        num_classes,
        g=cargs["g"],
        g_norm=cargs["g_norm"],
        g_head=cargs["g_head"],
        act=cargs["act"],
        head="mm_softmax",
        seed=cargs.get("seed", 0),
    )
    net.to_device("cuda")
    net.set_tf32(bool(cargs.get("tf32", 1)))
    net.set_lowrank_cov(bool(cargs.get("lowrank_cov", 1)))

    x0, _ = next(iter(test_loader))
    net.eval()
    net(x0.ravel())
    net.load(f"{args.ckpt}.bin")
    net.params_to_device()

    id_uq, id_pred = evaluate_id(net, test_loader, num_classes, full_uq=True)
    ood_loaders = build_ood_loaders(ds, val_batch_size=args.val_batch_size, data_root=args.data_root)
    ood_uq = evaluate_ood(id_pred, net, ood_loaders, num_classes) if ood_loaders else {}
    pruning_uq = (
        {}
        if args.skip_pruning or ds == "imagenet"
        else evaluate_bayesian_pruning(net, test_loader, num_classes, seed=cargs.get("seed", 0))
    )

    report = {
        "ckpt": args.ckpt,
        "dataset": ds,
        "id_uq": id_uq,
        "ood_uq": ood_uq,
        "pruning_uq": pruning_uq,
    }
    out_p = args.out_json or f"{args.ckpt}_uq.json"
    with open(out_p, "w") as f:
        json.dump(report, f, indent=2)

    print(f"=== UQ REPORT (RAW UNSCALED): {args.ckpt} ({ds}) ===")
    print(
        f"ID: Top1={id_uq['top1']*100:.2f}% Top5={id_uq['top5']*100:.2f}% "
        f"NLL={id_uq['nll']:.4f} ECE={id_uq['ece']:.4f} MCE={id_uq['mce']:.4f} Brier={id_uq['brier']:.4f}"
    )
    print("Failure Prediction:")
    for sc, d in id_uq["failure_prediction"].items():
        print(
            f"  {sc:10s}: AUROC={d['auroc']:.4f} AURC={d['aurc']:.4f} "
            f"Sel@80={d['sel_acc@80']*100:.2f}% Sel@90={d['sel_acc@90']*100:.2f}% Sel@95={d['sel_acc@95']*100:.2f}%"
        )
    print("OOD Detection (AUROC / FPR@95):")
    for ood_name, sd in ood_uq.items():
        parts = [f"{sc}={d['auroc']:.4f}/{d['fpr95']:.4f}" for sc, d in sd.items()]
        print(f"  {ood_name:20s}: " + "  ".join(parts))
    if pruning_uq:
        print("Bayesian Weight-Uncertainty Pruning (Top-1 %):")
        for m, sd in pruning_uq.items():
            parts = [f"{sp}:{d['top1']*100:.1f}%" for sp, d in sd.items()]
            print(f"  {m:24s}: " + "  ".join(parts))
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
