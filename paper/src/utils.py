"""
Evaluation utilities for DCD paper experiments.
"""

import time
import contextlib
from typing import Optional

import numpy as np
import torch

# Reproducibility
np.random.seed(42)
torch.manual_seed(42)


# ---------------------------------------------------------------------------
# Core metric helpers
# ---------------------------------------------------------------------------

def compute_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute AUROC (area under the ROC curve) without sklearn dependency.

    Parameters
    ----------
    scores : 1-D array of float — higher value = more likely REAL (class 1)
    labels : 1-D array of int   — 1 = REAL, 0 = FAKE

    Returns
    -------
    float in [0, 1]
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)

    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    # Mann-Whitney U / Wilcoxon AUC with proper ASCENDING ranks and tie averaging.
    # Higher score => more likely positive (label 1).  AUC of a perfect detector = 1.0.
    # (Earlier version used descending ranks, which returned 1 - AUC and was the
    #  source of the inverted numbers; tie averaging removes the heavy-tie artifact.)
    from scipy.stats import rankdata
    ranks = rankdata(scores)                       # ascending, ties -> average rank
    pos_rank_sum = float(ranks[labels == 1].sum())
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: Optional[float] = None,
) -> dict:
    """
    Compute a full suite of classification metrics.

    Parameters
    ----------
    scores    : 1-D float array, higher = more likely REAL
    labels    : 1-D int array, 1=REAL / 0=FAKE
    threshold : decision threshold on scores.  If None, the Youden-optimal
                threshold (maximises TPR - FPR on the provided data) is used.

    Returns
    -------
    dict with keys: auc, accuracy, precision, recall, f1, threshold
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)

    auc = compute_auc(scores, labels)

    # Find optimal threshold if not supplied
    if threshold is None:
        threshold = _youden_threshold(scores, labels)

    preds = (scores >= threshold).astype(np.int32)

    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    accuracy  = (tp + tn) / max(len(labels), 1)
    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1        = (2 * precision * recall) / max(precision + recall, 1e-9)

    return {
        "auc":       float(auc),
        "accuracy":  float(accuracy),
        "precision": float(precision),
        "recall":    float(recall),
        "f1":        float(f1),
        "threshold": float(threshold),
    }


def bootstrap_ci(
    scores: np.ndarray,
    labels: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Non-parametric bootstrap confidence interval for AUROC.

    Parameters
    ----------
    scores      : 1-D float array
    labels      : 1-D int array
    n_bootstrap : number of bootstrap resamples
    seed        : RNG seed for reproducibility

    Returns
    -------
    dict with keys: auc_mean, auc_lower (2.5th pct), auc_upper (97.5th pct)
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    rng    = np.random.default_rng(seed)

    n = len(scores)
    boot_aucs = np.empty(n_bootstrap, dtype=np.float64)

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_aucs[i] = compute_auc(scores[idx], labels[idx])

    # Drop NaN samples (degenerate bootstraps with only one class)
    valid = boot_aucs[~np.isnan(boot_aucs)]
    if len(valid) == 0:
        return {"auc_mean": float("nan"), "auc_lower": float("nan"), "auc_upper": float("nan")}

    return {
        "auc_mean":  float(valid.mean()),
        "auc_lower": float(np.percentile(valid, 2.5)),
        "auc_upper": float(np.percentile(valid, 97.5)),
    }


# ---------------------------------------------------------------------------
# Timing context manager
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def timer():
    """
    Context manager that records wall-clock time in milliseconds.

    Usage
    -----
    with timer() as t:
        do_work()
    print(t.elapsed_ms)   # float
    """
    state = _TimerState()
    t0 = time.perf_counter()
    try:
        yield state
    finally:
        state.elapsed_ms = (time.perf_counter() - t0) * 1000.0


class _TimerState:
    """Mutable holder so the context manager can write back elapsed_ms."""
    elapsed_ms: float = 0.0


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _youden_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    Return the threshold that maximises Youden's J = TPR - FPR.
    Evaluates every unique score value as a candidate threshold.
    """
    thresholds = np.unique(scores)
    best_j     = -np.inf
    best_t     = float(thresholds[len(thresholds) // 2])  # fallback: median

    n_pos = int((labels == 1).sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return best_t

    for t in thresholds:
        preds  = (scores >= t).astype(np.int32)
        tpr    = int(((preds == 1) & (labels == 1)).sum()) / n_pos
        fpr    = int(((preds == 1) & (labels == 0)).sum()) / n_neg
        j      = tpr - fpr
        if j > best_j:
            best_j = j
            best_t = t

    return float(best_t)


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n   = 500
    labels = rng.integers(0, 2, size=n)
    # Simulate a decent detector: real scores slightly higher
    scores = rng.uniform(0, 1, size=n) + 0.3 * labels

    metrics = compute_metrics(scores, labels)
    ci      = bootstrap_ci(scores, labels, n_bootstrap=200, seed=42)

    print("Metrics:", {k: f"{v:.4f}" for k, v in metrics.items()})
    print(f"Bootstrap CI: {ci['auc_lower']:.4f} – {ci['auc_mean']:.4f} – {ci['auc_upper']:.4f}")

    with timer() as t:
        _ = bootstrap_ci(scores, labels, n_bootstrap=500)
    print(f"bootstrap_ci(500 resamples) took {t.elapsed_ms:.1f} ms")
