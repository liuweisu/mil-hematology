"""Metrics, with uncertainty, and a check on where attention actually looks."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)


def bag_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Sample-level metrics.

    AUROC and average precision are reported together because they answer different
    questions: with rare positives, AUROC can look respectable while precision at any
    usable threshold is poor. The Brier score is included because a screening model
    that will sit next to a clinical decision needs to be calibrated, not merely
    well-ranked.
    """
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    if labels.min() == labels.max():
        return {
            "auroc": float("nan"),
            "ap": float("nan"),
            "balanced_accuracy": float("nan"),
            "brier": float(brier_score_loss(labels, scores, pos_label=1)),
        }
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, scores >= threshold)),
        "brier": float(brier_score_loss(labels, scores, pos_label=1)),
    }


def bootstrap_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    metric: str = "auroc",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval over samples.

    A single test AUROC on a few hundred samples carries more uncertainty than its
    decimal places suggest, so every headline number in the README is reported with
    this interval.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    n = labels.shape[0]
    values: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if labels[idx].min() == labels[idx].max():
            continue
        values.append(bag_metrics(labels[idx], scores[idx])[metric])
    if not values:
        return float("nan"), float("nan")
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def instance_localisation_auroc(
    instance_labels: list[np.ndarray], instance_scores: list[np.ndarray]
) -> float:
    """Does the model's attention land on the cells that carry the signal?

    Computed over the instances of positive bags only, pooling every cell from every
    such bag: the label is whether that cell is abnormal, the score is the model's
    attention weight. The model never sees instance labels during training, so this
    measures weak supervision discovering the right cells — the property that decides
    whether a haematologist can be shown the cells behind a flag.

    Returns NaN when no positive bag contains a known abnormal cell.
    """
    labels, scores = [], []
    for lab, sc in zip(instance_labels, instance_scores, strict=False):
        keep = ~np.isnan(sc)
        if lab[keep].max(initial=0) > 0:
            labels.append(lab[keep])
            scores.append(sc[keep])
    if not labels:
        return float("nan")
    flat_labels = np.concatenate(labels)
    flat_scores = np.concatenate(scores)
    if flat_labels.min() == flat_labels.max():
        return float("nan")
    return float(roc_auc_score(flat_labels, flat_scores))


def summarise(values: list[float]) -> dict[str, float]:
    """Mean and standard deviation across repeated runs, ignoring NaNs."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1) if arr.size > 1 else 0.0),
        "n": int(arr.size),
    }
