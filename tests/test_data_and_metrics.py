"""The simulation's contract, and metric behaviour at the edges."""

from __future__ import annotations

import numpy as np

from milhem.data.synthetic import SyntheticConfig, make_synthetic_bags
from milhem.metrics import bag_metrics, bootstrap_ci, instance_localisation_auroc, summarise


def test_label_matches_the_presence_of_abnormal_cells() -> None:
    bags = make_synthetic_bags(SyntheticConfig(n_bags=60, bag_size=80), seed=0)
    for bag in bags:
        has_abnormal = bool(bag.instance_labels.sum() > 0)
        assert has_abnormal == bool(bag.label)


def test_prevalence_is_respected_on_average() -> None:
    config = SyntheticConfig(n_bags=120, bag_size=400, prevalence=0.05)
    bags = [b for b in make_synthetic_bags(config, seed=1) if b.label == 1]
    observed = np.mean([b.instance_labels.mean() for b in bags])
    assert 0.03 < observed < 0.07


def test_simulation_is_reproducible() -> None:
    a = make_synthetic_bags(SyntheticConfig(n_bags=5), seed=7)
    b = make_synthetic_bags(SyntheticConfig(n_bags=5), seed=7)
    assert np.allclose(a[0].instances, b[0].instances)


def test_metrics_on_a_perfect_and_a_useless_model() -> None:
    labels = np.array([0, 0, 1, 1])
    assert bag_metrics(labels, np.array([0.1, 0.2, 0.8, 0.9]))["auroc"] == 1.0
    assert bag_metrics(labels, np.array([0.9, 0.8, 0.2, 0.1]))["auroc"] == 0.0


def test_metrics_survive_a_single_class() -> None:
    out = bag_metrics(np.zeros(4, dtype=int), np.array([0.1, 0.2, 0.3, 0.4]))
    assert np.isnan(out["auroc"]) and not np.isnan(out["brier"])


def test_bootstrap_interval_brackets_the_estimate() -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 200)
    scores = labels * 0.6 + rng.random(200) * 0.4
    point = bag_metrics(labels, scores)["auroc"]
    lo, hi = bootstrap_ci(labels, scores, n_boot=300, seed=0)
    assert lo <= point <= hi


def test_instance_localisation_uses_positive_bags_only() -> None:
    # A negative bag has no abnormal cell, so it carries no information about whether
    # attention found anything, and must not enter the score.
    positive_labels = [np.array([0.0, 1.0, 0.0])]
    positive_scores = [np.array([0.1, 0.9, 0.2])]
    negative_labels = [np.zeros(3)]
    negative_scores = [np.array([0.9, 0.8, 0.7])]
    both = instance_localisation_auroc(
        positive_labels + negative_labels, positive_scores + negative_scores
    )
    assert both == instance_localisation_auroc(positive_labels, positive_scores) == 1.0


def test_summarise_ignores_missing_values() -> None:
    out = summarise([0.8, float("nan"), 0.6])
    assert out["n"] == 2 and abs(out["mean"] - 0.7) < 1e-9
