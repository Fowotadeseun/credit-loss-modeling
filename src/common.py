"""Shared metrics and helpers for the credit and loss modeling projects."""
import json
import os
import random

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """AUC from the rank-sum formula, with average ranks for ties."""
    from scipy.stats import rankdata

    y = np.asarray(y)
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ks_stat(y: np.ndarray, p: np.ndarray) -> float:
    """Kolmogorov-Smirnov separation between the score distributions of bads and goods."""
    order = np.argsort(p)
    y = np.asarray(y)[order]
    cum_bad = np.cumsum(y) / y.sum()
    cum_good = np.cumsum(1 - y) / (1 - y).sum()
    return float(np.max(np.abs(cum_bad - cum_good)))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def log_loss(y, p, eps=1e-7) -> float:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(y, p, bins=10) -> float:
    """Expected calibration error over equal-count bins."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    out = 0.0
    for idx in np.array_split(order, bins):
        out += len(idx) / len(p) * abs(p[idx].mean() - y[idx].mean())
    return float(out)


def reliability(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    return [(float(p[i].mean()), float(y[i].mean()), int(len(i))) for i in np.array_split(order, bins)]


def binary_report(y, p) -> dict:
    return {
        "auc": fast_auc(y, p),
        "ks": ks_stat(y, p),
        "brier": brier(y, p),
        "log_loss": log_loss(y, p),
        "ece": ece(y, p),
        "mean_pred": float(np.mean(p)),
        "event_rate": float(np.mean(y)),
    }


def paired_bootstrap_auc(y, p_a, p_b, n_boot=1000, seed=0) -> dict:
    """Bootstrap the AUC difference (a minus b) on the same resampled rows."""
    rng = np.random.default_rng(seed)
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    n = len(y)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        diffs[b] = fast_auc(y[i], p_a[i]) - fast_auc(y[i], p_b[i])
    return {
        "diff": fast_auc(y, p_a) - fast_auc(y, p_b),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
        "n_boot": n_boot,
    }


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
