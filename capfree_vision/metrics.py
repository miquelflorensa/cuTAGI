"""Exact single-pass probabilistic evaluation metrics: Top-1, Top-5, NLL, ECE, Brier, Err-AUROC."""

from typing import Dict
import numpy as np


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_auroc(scores: np.ndarray, is_pos: np.ndarray) -> float:
    pos = is_pos.astype(bool)
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    s_sorted = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    rank_sum = float(ranks[pos].sum())
    return float((rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def evaluate_model(net, loader, num_classes: int) -> Dict[str, float]:
    """Single-pass evaluation returning Top-1, Top-5, NLL, ECE, Brier, Err-AUROC, prob_sum."""
    net.eval()
    all_probs = []
    all_labels = []
    for x, y in loader:
        mu, _ = net.forward(x, propagate_movable_variance=False)
        p = np.asarray(mu, dtype=np.float32).reshape(-1, num_classes)
        all_probs.append(p)
        all_labels.append(np.asarray(y, dtype=np.int64))

    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    n = len(labels)

    prob_sum = float(probs.sum(axis=1).mean())
    p_clip = np.clip(probs.astype(np.float64), 1e-12, 1.0)
    p_norm = p_clip / np.maximum(p_clip.sum(axis=1, keepdims=True), 1e-12)

    preds = probs.argmax(axis=1)
    top1 = float((preds == labels).mean())
    k = min(5, num_classes)
    top5_idx = np.argpartition(probs, -k, axis=1)[:, -k:]
    top5 = float(np.any(top5_idx == labels[:, None], axis=1).mean())

    p_true = p_clip[np.arange(n), labels]
    nll = float(-np.log(p_true).mean())
    ece = compute_ece(p_norm, labels, n_bins=15)
    brier = float((np.sum(p_norm ** 2, axis=1) - 2.0 * p_norm[np.arange(n), labels] + 1.0).mean())

    errors = (preds != labels)
    msp_err_auroc = compute_auroc(1.0 - p_norm.max(axis=1), errors)
    ent = -np.sum(p_norm * np.log(np.clip(p_norm, 1e-12, 1.0)), axis=1)
    ent_err_auroc = compute_auroc(ent, errors)

    return {
        "top1": top1,
        "err1": 1.0 - top1,
        "top5": top5,
        "nll": nll,
        "ece": ece,
        "brier": brier,
        "err_auroc_msp": msp_err_auroc,
        "err_auroc_ent": ent_err_auroc,
        "prob_sum": prob_sum,
    }
