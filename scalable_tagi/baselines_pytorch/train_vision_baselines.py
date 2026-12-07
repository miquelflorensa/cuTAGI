"""Matched leak-free PyTorch Vision Baselines for Scalable TAGI comparison.

Matches scalable_tagi/models.py, scalable_tagi/data.py, and scalable_tagi/metrics.py 1-to-1:
  - Identical ResNet-18 architecture (Conv3x3 stem, 4 stages, AvgPool2d(4), Linear head)
  - Identical 45k/5k/10k stratified train/val/test split (val_split_seed=42)
  - Identical transforms, batch sizes, OOD loaders, and raw unscaled UQ evaluation suite
  - Supports: sgd (single seed), ensemble (aggregates saved sgd seeds), mcdropout (T=32), ivon (T=32)
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/mf/cap-free/cuTAGI-scalable")
from scalable_tagi.data import build_loaders, build_ood_loaders
from scalable_tagi.metrics import (
    compute_auroc,
    compute_aurc_and_selective,
    compute_ece_mce,
    compute_fpr_at_tpr,
    uncertainty_scores,
)


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, down: bool = False, drop_p: float = 0.0):
        super().__init__()
        stride = 2 if down else 1
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.drop = nn.Dropout2d(drop_p) if drop_p > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        if down:
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=2, padding=0, bias=False),
                nn.BatchNorm2d(cout),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class MatchedResNet18(nn.Module):
    def __init__(self, num_classes: int, drop_p: float = 0.0):
        super().__init__()
        self.conv0 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn0 = nn.BatchNorm2d(64)
        cfgs = [
            (64, 64, False),
            (64, 64, False),
            (64, 128, True),
            (128, 128, False),
            (128, 256, True),
            (256, 256, False),
            (256, 512, True),
            (512, 512, False),
        ]
        self.blocks = nn.Sequential(*[BasicBlock(ci, co, dn, drop_p) for ci, co, dn in cfgs])
        self.pool = nn.AvgPool2d(4)
        self.head_drop = nn.Dropout(drop_p) if drop_p > 0.0 else nn.Identity()
        self.fc = nn.Linear(512, num_classes, bias=True)

    def forward(self, x):
        x = F.relu(self.bn0(self.conv0(x)), inplace=True)
        x = self.blocks(x)
        x = self.pool(x).flatten(1)
        x = self.head_drop(x)
        return self.fc(x)


def eval_pred_dict(pred: Dict[str, np.ndarray], num_classes: int, full_uq: bool = False) -> Dict:
    probs = pred["mu_a"]
    labels = pred["labels"]
    n = len(labels)
    prob_sum = float(probs.sum(axis=1).mean())
    p_clip = np.clip(probs.astype(np.float64), 1e-12, 1.0)
    p_norm = p_clip / np.maximum(p_clip.sum(axis=1, keepdims=True), 1e-12)
    preds = probs.argmax(axis=1)
    top1 = float((preds == labels).mean())
    k = min(5, num_classes)
    top5_idx = np.argpartition(probs, -k, axis=1)[:, -k:]
    top5 = float(np.any(top5_idx == labels[:, None], axis=1).mean())
    nll = float(-np.log(p_clip[np.arange(n), labels]).mean())
    ece, mce = compute_ece_mce(p_norm, labels, n_bins=15)
    brier = float((np.sum(p_norm ** 2, axis=1) - 2.0 * p_norm[np.arange(n), labels] + 1.0).mean())
    scores = uncertainty_scores(pred)
    errors = preds != labels
    res = {
        "top1": top1,
        "err1": 1.0 - top1,
        "top5": top5,
        "nll": nll,
        "ece": ece,
        "mce": mce,
        "brier": brier,
        "prob_sum": prob_sum,
        "mean_epivar": float(scores["epivar"].mean()),
        "mean_logitvar": float(scores["logitvar"].mean()),
        "err_auroc_msp": compute_auroc(scores["msp"], errors),
        "err_auroc_ent": compute_auroc(scores["entropy"], errors),
        "err_auroc_epivar": compute_auroc(scores["epivar"], errors),
    }
    if full_uq:
        fail = {}
        for name, sc in scores.items():
            d = {"auroc": compute_auroc(sc, errors)}
            d.update(compute_aurc_and_selective(sc, errors))
            fail[name] = d
        res["failure_prediction"] = fail
    return res


def eval_ood_dicts(id_pred: Dict[str, np.ndarray], ood_preds: Dict[str, Dict[str, np.ndarray]]) -> Dict:
    id_scores = uncertainty_scores(id_pred)
    n_id = len(id_pred["labels"])
    results = {}
    for ood_name, ood_pred in ood_preds.items():
        ood_scores = uncertainty_scores(ood_pred)
        n_ood = len(ood_pred["labels"])
        is_ood = np.concatenate([np.zeros(n_id, dtype=bool), np.ones(n_ood, dtype=bool)])
        per_score = {}
        for sname in id_scores:
            comb = np.concatenate([id_scores[sname], ood_scores[sname]])
            per_score[sname] = {
                "auroc": compute_auroc(comb, is_ood),
                "fpr95": compute_fpr_at_tpr(comb, is_ood, target_tpr=0.95),
            }
        results[ood_name] = per_score
    return results


@torch.no_grad()
def predict_single(model: nn.Module, loader, device: torch.device) -> Dict[str, np.ndarray]:
    model.eval()
    mu_a_l, mu_z_l, y_l = [], [], []
    for x, y in loader:
        xt = torch.from_numpy(x).to(device, non_blocking=True)
        z = model(xt)
        p = F.softmax(z, dim=-1)
        mu_z_l.append(z.cpu().numpy().astype(np.float32))
        mu_a_l.append(p.cpu().numpy().astype(np.float32))
        y_l.append(np.asarray(y, dtype=np.int64))
    mu_a = np.concatenate(mu_a_l, axis=0)
    mu_z = np.concatenate(mu_z_l, axis=0)
    return {
        "mu_a": mu_a,
        "var_a": np.zeros_like(mu_a),
        "mu_z": mu_z,
        "var_z": np.zeros_like(mu_z),
        "labels": np.concatenate(y_l, axis=0),
    }


@torch.no_grad()
def predict_mcdropout(model: nn.Module, loader, device: torch.device, mc_samples: int = 32) -> Dict[str, np.ndarray]:
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train()
    mu_a_l, var_a_l, mu_z_l, var_z_l, y_l = [], [], [], [], []
    for x, y in loader:
        xt = torch.from_numpy(x).to(device, non_blocking=True)
        zs = []
        ps = []
        for _ in range(mc_samples):
            z = model(xt)
            zs.append(z)
            ps.append(F.softmax(z, dim=-1))
        z_stack = torch.stack(zs, dim=0)
        p_stack = torch.stack(ps, dim=0)
        mu_z_l.append(z_stack.mean(0).cpu().numpy().astype(np.float32))
        var_z_l.append(z_stack.var(0, unbiased=False).cpu().numpy().astype(np.float32))
        mu_a_l.append(p_stack.mean(0).cpu().numpy().astype(np.float32))
        var_a_l.append(p_stack.var(0, unbiased=False).cpu().numpy().astype(np.float32))
        y_l.append(np.asarray(y, dtype=np.int64))
    return {
        "mu_a": np.concatenate(mu_a_l, axis=0),
        "var_a": np.concatenate(var_a_l, axis=0),
        "mu_z": np.concatenate(mu_z_l, axis=0),
        "var_z": np.concatenate(var_z_l, axis=0),
        "labels": np.concatenate(y_l, axis=0),
    }


@torch.no_grad()
def predict_ivon(model: nn.Module, optimizer, loader, device: torch.device, mc_samples: int = 32) -> Dict[str, np.ndarray]:
    model.eval()
    # Collect inputs once on CPU to reuse cleanly across posterior draws? Or sample per batch.
    # Sampling per-batch with fixed MC seed per batch or drawing T models across full loader is cleaner and matches exact BMA!
    # Drawing T weight samples and running each sample across the loader gives consistent posterior draws across the dataset.
    n_batches = 0
    sum_p, sum_p2, sum_z, sum_z2 = [], [], [], []
    y_l = []
    for t in range(mc_samples):
        with optimizer.sampled_params():
            for bi, (x, y) in enumerate(loader):
                xt = torch.from_numpy(x).to(device, non_blocking=True)
                z = model(xt)
                p = F.softmax(z, dim=-1)
                zn = z.cpu().numpy().astype(np.float64)
                pn = p.cpu().numpy().astype(np.float64)
                if t == 0:
                    sum_z.append(zn)
                    sum_z2.append(zn * zn)
                    sum_p.append(pn)
                    sum_p2.append(pn * pn)
                    y_l.append(np.asarray(y, dtype=np.int64))
                else:
                    sum_z[bi] += zn
                    sum_z2[bi] += zn * zn
                    sum_p[bi] += pn
                    sum_p2[bi] += pn * pn
    mu_a = np.concatenate([s / mc_samples for s in sum_p], axis=0)
    var_a = np.maximum(np.concatenate([s2 / mc_samples for s2 in sum_p2], axis=0) - mu_a ** 2, 0.0)
    mu_z = np.concatenate([s / mc_samples for s in sum_z], axis=0)
    var_z = np.maximum(np.concatenate([s2 / mc_samples for s2 in sum_z2], axis=0) - mu_z ** 2, 0.0)
    return {
        "mu_a": mu_a.astype(np.float32),
        "var_a": var_a.astype(np.float32),
        "mu_z": mu_z.astype(np.float32),
        "var_z": var_z.astype(np.float32),
        "labels": np.concatenate(y_l, axis=0),
    }


def predict_ensemble(models: List[nn.Module], loader, device: torch.device) -> Dict[str, np.ndarray]:
    preds = [predict_single(m, loader, device) for m in models]
    ps = np.stack([d["mu_a"].astype(np.float64) for d in preds], axis=0)
    zs = np.stack([d["mu_z"].astype(np.float64) for d in preds], axis=0)
    return {
        "mu_a": ps.mean(axis=0).astype(np.float32),
        "var_a": ps.var(axis=0, ddof=0).astype(np.float32),
        "mu_z": zs.mean(axis=0).astype(np.float32),
        "var_z": zs.var(axis=0, ddof=0).astype(np.float32),
        "labels": preds[0]["labels"],
    }


def log_uq_report(tag: str, label: str, id_uq: Dict, ood_uq: Dict):
    print(
        f"[{tag}] TEST ({label}) | Top1={id_uq['top1']*100:.2f}% Top5={id_uq['top5']*100:.2f}% "
        f"NLL={id_uq['nll']:.4f} ECE={id_uq['ece']:.4f} MCE={id_uq['mce']:.4f} Brier={id_uq['brier']:.4f}",
        flush=True,
    )
    fp = id_uq["failure_prediction"]
    print(
        f"[{tag}] FAIL ({label}) | AUROC(msp/ent/epi/eng)="
        f"{fp['msp']['auroc']:.4f}/{fp['entropy']['auroc']:.4f}/{fp['epivar']['auroc']:.4f}/{fp['energy']['auroc']:.4f} | "
        f"AURC(msp/epi)={fp['msp']['aurc']:.4f}/{fp['epivar']['aurc']:.4f} | "
        f"Sel@80(msp/epi)={fp['msp']['sel_acc@80']*100:.2f}%/{fp['epivar']['sel_acc@80']*100:.2f}%",
        flush=True,
    )
    for ood_name, sd in ood_uq.items():
        msp, ent, epi, eng = sd["msp"], sd["entropy"], sd["epivar"], sd["energy"]
        print(
            f"[{tag}] OOD ({label}) {ood_name:18s} | AUROC(msp/ent/epi/eng)="
            f"{msp['auroc']:.4f}/{ent['auroc']:.4f}/{epi['auroc']:.4f}/{eng['auroc']:.4f} | "
            f"FPR95={msp['fpr95']:.4f}/{ent['fpr95']:.4f}/{epi['fpr95']:.4f}/{eng['fpr95']:.4f}",
            flush=True,
        )


def run_eval_bundle(tag: str, label: str, predict_fn, test_loader, ood_loaders, num_classes: int) -> Dict:
    id_pred = predict_fn(test_loader)
    id_uq = eval_pred_dict(id_pred, num_classes, full_uq=True)
    ood_preds = {k: predict_fn(ld) for k, ld in ood_loaders.items()}
    ood_uq = eval_ood_dicts(id_pred, ood_preds)
    log_uq_report(tag, label, id_uq, ood_uq)
    return {"id_uq": id_uq, "ood_uq": ood_uq}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--method", choices=["sgd", "mcdropout", "ivon", "ensemble"], required=True)
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], required=True)
    p.add_argument("--data_root", type=str, default="/home/mf/data")
    p.add_argument("--out_dir", type=str, default="/home/mf/cap-free/runs_scalable/baselines")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--val_batch_size", type=int, default=256)
    p.add_argument("--val_split", type=int, default=5000)
    p.add_argument("--val_split_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--drop_p", type=float, default=0.1)
    p.add_argument("--mc_samples", type=int, default=32)
    p.add_argument("--ivon_hess_init", type=float, default=0.5)
    p.add_argument("--ivon_beta2", type=float, default=0.99999)
    p.add_argument("--ensemble_ckpts", type=str, default="", help="Comma-separated .pt checkpoint paths for ensemble")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    train_loader, val_loader, test_loader, num_classes, n_train = build_loaders(
        args.dataset,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        data_root=args.data_root,
        seed=args.seed,
        val_split=args.val_split,
        val_split_seed=args.val_split_seed,
    )
    ood_loaders = build_ood_loaders(args.dataset, val_batch_size=args.val_batch_size, data_root=args.data_root)

    if args.method == "ensemble":
        ckpts = [c.strip() for c in args.ensemble_ckpts.split(",") if c.strip()]
        models = []
        for cp in ckpts:
            m = MatchedResNet18(num_classes, drop_p=0.0).to(device)
            sd = torch.load(cp, map_location=device, weights_only=True)
            m.load_state_dict(sd["model"])
            m.eval()
            models.append(m)
        t0 = time.time()
        res = run_eval_bundle(
            args.tag,
            f"ensemble_M{len(models)}",
            lambda ld: predict_ensemble(models, ld, device),
            test_loader,
            ood_loaders,
            num_classes,
        )
        out = {"args": vars(args), "members": ckpts, "test_final": res, "wall_min": (time.time() - t0) / 60.0}
        out_p = os.path.join(args.out_dir, f"{args.tag}.json")
        with open(out_p, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[{args.tag}] Saved -> {out_p}", flush=True)
        return

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    drop_p = args.drop_p if args.method == "mcdropout" else 0.0
    model = MatchedResNet18(num_classes, drop_p=drop_p).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[{args.tag}] method={args.method} dataset={args.dataset} n_train={n_train} "
        f"params={n_params:,} epochs={args.epochs} seed={args.seed} lr={args.lr} wd={args.weight_decay}",
        flush=True,
    )

    if args.method in ("sgd", "mcdropout"):
        optimizer = torch.optim.SGD(
            model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay, nesterov=False
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.0)
    elif args.method == "ivon":
        import ivon
        optimizer = ivon.IVON(
            model.parameters(),
            lr=args.lr,
            ess=float(n_train),
            hess_init=args.ivon_hess_init,
            beta1=0.9,
            beta2=args.ivon_beta2,
            weight_decay=args.weight_decay,
        )
        # 5-epoch linear warmup + cosine annealing (standard IVON CIFAR recipe)
        warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0 / 5.0, total_iters=5)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs - 5, eta_min=0.0)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[5])

    best_val_top1 = -1.0
    best_state = None
    best_opt_state = None
    hist = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        n_b = 0
        for x, y in train_loader:
            xt = torch.from_numpy(x).to(device, non_blocking=True)
            yt = torch.from_numpy(y).long().to(device, non_blocking=True)
            if args.method == "ivon":
                with optimizer.sampled_params(train=True):
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(xt)
                    loss = F.cross_entropy(logits, yt)
                    loss.backward()
                optimizer.step()
            else:
                optimizer.zero_grad(set_to_none=True)
                logits = model(xt)
                loss = F.cross_entropy(logits, yt)
                loss.backward()
                optimizer.step()
            loss_sum += float(loss.item())
            n_b += 1
        scheduler.step()

        # Fast validation check every epoch (point-mean for IVON during training, standard eval for SGD/MCD)
        if ep == 1 or ep % 10 == 0 or ep >= args.epochs - 15:
            val_pred = predict_single(model, val_loader, device)
            val_m = eval_pred_dict(val_pred, num_classes, full_uq=False)
            if val_m["top1"] > best_val_top1:
                best_val_top1 = val_m["top1"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if args.method == "ivon":
                    import copy
                    best_opt_state = copy.deepcopy(optimizer.state_dict())
            hist.append({"epoch": ep, "tr_loss": loss_sum / max(n_b, 1), "val": val_m})
            if ep == 1 or ep % 20 == 0 or ep == args.epochs:
                print(
                    f"[{args.tag}] ep {ep:3d}/{args.epochs} | tr_loss={loss_sum/max(n_b,1):.4f} "
                    f"val_top1={val_m['top1']*100:.2f}% val_nll={val_m['nll']:.4f} val_ece={val_m['ece']:.4f} "
                    f"({(time.time()-t0)/60:.2f}m)",
                    flush=True,
                )

    final_ckpt = os.path.join(args.out_dir, f"{args.tag}_final.pt")
    torch.save({"model": model.state_dict(), "args": vars(args)}, final_ckpt)
    best_ckpt = os.path.join(args.out_dir, f"{args.tag}_best.pt")
    if best_state is not None:
        torch.save({"model": best_state, "args": vars(args)}, best_ckpt)

    def make_pred_fn(m, opt):
        if args.method == "sgd":
            return lambda ld: predict_single(m, ld, device)
        if args.method == "mcdropout":
            return lambda ld: predict_mcdropout(m, ld, device, mc_samples=args.mc_samples)
        return lambda ld: predict_ivon(m, opt, ld, device, mc_samples=args.mc_samples)

    test_final = run_eval_bundle(args.tag, "final", make_pred_fn(model, optimizer), test_loader, ood_loaders, num_classes)

    test_best = {}
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if args.method == "ivon" and best_opt_state is not None:
            optimizer.load_state_dict(best_opt_state)
        test_best = run_eval_bundle(args.tag, "best_val", make_pred_fn(model, optimizer), test_loader, ood_loaders, num_classes)

    wall_min = (time.time() - t0) / 60.0
    out = {
        "args": vars(args),
        "n_params": n_params,
        "best_val_top1": best_val_top1,
        "wall_min": wall_min,
        "test_final": test_final,
        "test_best": test_best,
        "hist": hist,
    }
    out_p = os.path.join(args.out_dir, f"{args.tag}.json")
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[{args.tag}] DONE wall={wall_min:.2f}m -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
