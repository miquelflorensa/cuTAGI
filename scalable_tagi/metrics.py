"""Comprehensive Bayesian UQ evaluation suite for Scalable TAGI.

Covers:
  1. ID Calibration (raw unscaled): Top-1, Top-5, NLL, ECE (15-bin), MCE, Brier
  2. Failure Prediction: AUROC, AURC, E-AURC, Selective Accuracy @80/90/95%
     across MSP, Entropy, EpiVar(A), LogitVar(Z), and Energy(-logsumexp(mu_Z))
  3. Near/Far OOD Detection: AUROC and FPR@95 across all 5 uncertainty scores
  4. Bayesian Weight-Uncertainty Pruning: Posterior SNR |mu|/sigma vs |mu| vs Random
"""

from typing import Dict, List, Tuple
import numpy as np


def compute_ece_mce(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Tuple[float, float]:
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            gap = abs(float(acc[mask].mean()) - float(conf[mask].mean()))
            ece += (cnt / n) * gap
            mce = max(mce, gap)
    return float(ece), float(mce)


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


def compute_fpr_at_tpr(scores: np.ndarray, is_pos: np.ndarray, target_tpr: float = 0.95) -> float:
    """FPR of negatives (ID) at target TPR of positives (OOD), higher score = more uncertain/OOD."""
    pos_scores = np.sort(scores[is_pos.astype(bool)])
    neg_scores = scores[~is_pos.astype(bool)]
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return 1.0
    # Threshold such that at least target_tpr of OOD samples have score >= thresh
    idx = max(0, int(np.floor((1.0 - target_tpr) * len(pos_scores))))
    thresh = pos_scores[idx]
    return float((neg_scores >= thresh).mean())


def compute_aurc_and_selective(scores: np.ndarray, errors: np.ndarray) -> Dict[str, float]:
    """Computes AURC, E-AURC, and selective accuracy at 80%/90%/95% coverage (lower score = more confident)."""
    order = np.argsort(scores, kind="mergesort")
    err_sorted = errors.astype(np.float64)[order]
    n = len(err_sorted)
    cum_err = np.cumsum(err_sorted)
    coverages = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_err / coverages
    aurc = float(risks.mean())
    r_full = float(err_sorted.mean())
    opt_aurc = r_full + (1.0 - r_full) * np.log(max(1.0 - r_full, 1e-12)) if r_full < 1.0 else 1.0
    e_aurc = float(aurc - opt_aurc)
    out = {"aurc": aurc, "e_aurc": e_aurc}
    for cov in (0.80, 0.90, 0.95):
        k = max(1, int(round(cov * n)))
        out[f"sel_acc@{int(cov * 100)}"] = float(1.0 - cum_err[k - 1] / k)
    return out


def extract_predictions(net, loader, num_classes: int) -> Dict[str, np.ndarray]:
    """Single-pass extraction of post-softmax (mu_A, var_A) and pre-softmax (mu_Z, var_Z)."""
    net.eval()
    mu_a_list, var_a_list, mu_z_list, var_z_list, y_list = [], [], [], [], []
    for x, y in loader:
        bs = x.shape[0]
        mu_a, var_a = net(x.ravel())
        mu_z, var_z = net.get_pre_outputs()
        n = bs * num_classes
        mu_a_list.append(np.asarray(mu_a[:n], dtype=np.float32).reshape(bs, num_classes))
        var_a_list.append(np.asarray(var_a[:n], dtype=np.float32).reshape(bs, num_classes))
        mu_z_list.append(np.asarray(mu_z[:n], dtype=np.float32).reshape(bs, num_classes))
        var_z_list.append(np.asarray(var_z[:n], dtype=np.float32).reshape(bs, num_classes))
        y_list.append(np.asarray(y, dtype=np.int64))

    return {
        "mu_a": np.concatenate(mu_a_list, axis=0),
        "var_a": np.concatenate(var_a_list, axis=0),
        "mu_z": np.concatenate(mu_z_list, axis=0),
        "var_z": np.concatenate(var_z_list, axis=0),
        "labels": np.concatenate(y_list, axis=0),
    }


def uncertainty_scores(pred: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Computes five scalar uncertainty scores (higher = more uncertain)."""
    p = np.clip(pred["mu_a"].astype(np.float64), 1e-12, 1.0)
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    va = np.maximum(pred["var_a"].astype(np.float64), 0.0)
    mz = pred["mu_z"].astype(np.float64)
    vz = np.maximum(pred["var_z"].astype(np.float64), 0.0)

    mz_max = mz.max(axis=1, keepdims=True)
    lse = mz_max[:, 0] + np.log(np.sum(np.exp(mz - mz_max), axis=1))
    return {
        "msp": 1.0 - p.max(axis=1),
        "entropy": -np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=1),
        "epivar": np.sum(va, axis=1),
        "logitvar": np.mean(vz, axis=1),
        "energy": -lse,
    }


def evaluate_id(net, loader, num_classes: int, full_uq: bool = False) -> Dict:
    """Evaluates ID accuracy, calibration, and (optionally) full failure prediction & TS."""
    pred = extract_predictions(net, loader, num_classes)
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
        return res, pred
    return res


def evaluate_ood(
    id_pred: Dict[str, np.ndarray],
    net,
    ood_loaders: Dict[str, object],
    num_classes: int,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Evaluates Near & Far OOD AUROC and FPR@95 across all 5 uncertainty scores."""
    id_scores = uncertainty_scores(id_pred)
    n_id = len(id_pred["labels"])
    results = {}
    for ood_name, loader in ood_loaders.items():
        ood_pred = extract_predictions(net, loader, num_classes)
        ood_scores = uncertainty_scores(ood_pred)
        n_ood = len(ood_pred["labels"])
        is_ood = np.concatenate([np.zeros(n_id, dtype=bool), np.ones(n_ood, dtype=bool)])
        per_score = {}
        for sname in id_scores:
            comb = np.concatenate([id_scores[sname], ood_scores[sname]])
            per_score[sname] = {
                "auroc": compute_auroc(comb, is_ood),
                "fpr95": compute_fpr_at_tpr(comb, is_ood, target_tpr=0.95),
                "id_mean": float(id_scores[sname].mean()),
                "ood_mean": float(ood_scores[sname].mean()),
            }
        results[ood_name] = per_score
    return results


def evaluate_bayesian_pruning(
    net,
    val_loader,
    num_classes: int,
    sparsities: List[float] = (0.0, 0.25, 0.50, 0.70, 0.80, 0.90, 0.95),
    seed: int = 0,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Per-layer and output-head Bayesian weight-uncertainty pruning.

    Evaluates:
      - Per-layer uniform sparsity across Conv/Linear: Bayesian SNR (|mu|/sigma) vs Magnitude (|mu|) vs Random
      - Output-head-only pruning: Bayesian SNR (|mu|/sigma) vs Posterior Precision (1/var) vs Magnitude (|mu|) vs Random
    """
    orig_sd = net.state_dict()
    weight_keys = [k for k in orig_sd if ("Conv" in k or "Linear" in k)]
    linear_keys = [k for k in orig_sd if "Linear" in k]
    head_key = linear_keys[-1] if linear_keys else None

    rng = np.random.default_rng(seed)
    layer_scores = {}
    for k in weight_keys:
        mu = np.asarray(orig_sd[k][0], dtype=np.float64)
        var = np.maximum(np.asarray(orig_sd[k][1], dtype=np.float64), 1e-12)
        layer_scores[k] = {
            "bayesian_snr": np.abs(mu) / np.sqrt(var),
            "precision": 1.0 / var,
            "magnitude": np.abs(mu),
            "random": rng.random(len(mu)),
        }

    def eval_masked(target_keys, score_name: str, sp: float):
        if sp <= 0.0:
            net.load_state_dict(orig_sd)
            net.params_to_device()
        else:
            pruned = {}
            for k in orig_sd:
                mu, var, mub, varb = orig_sd[k]
                if k in target_keys:
                    sc = layer_scores[k][score_name]
                    thresh = float(np.quantile(sc, sp))
                    keep = (sc >= thresh).astype(np.float32)
                    mu_p = (np.asarray(mu, dtype=np.float32) * keep).tolist()
                    var_p = (np.asarray(var, dtype=np.float32) * keep).tolist()
                    pruned[k] = (mu_p, var_p, mub, varb)
                else:
                    pruned[k] = (mu, var, mub, varb)
            net.load_state_dict(pruned)
            net.params_to_device()
        ev = evaluate_id(net, val_loader, num_classes, full_uq=False)
        return {"top1": ev["top1"], "nll": ev["nll"], "ece": ev["ece"], "brier": ev["brier"]}

    report: Dict[str, Dict[str, Dict[str, float]]] = {}
    for m in ("bayesian_snr", "magnitude", "random"):
        report[f"per_layer:{m}"] = {
            f"{int(round(sp * 100))}%": eval_masked(weight_keys, m, sp) for sp in sparsities
        }
    if head_key is not None:
        for m in ("bayesian_snr", "precision", "magnitude", "random"):
            report[f"head_only:{m}"] = {
                f"{int(round(sp * 100))}%": eval_masked([head_key], m, sp) for sp in sparsities
            }

    net.load_state_dict(orig_sd)
    net.params_to_device()
    return report
