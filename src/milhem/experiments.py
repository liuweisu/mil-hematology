"""The experiments the README reports: pooling comparison and a prevalence sweep."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .data.bags import split_bags
from .data.synthetic import SyntheticConfig, make_synthetic_bags
from .metrics import bootstrap_ci, summarise
from .models.mil import ModelConfig
from .train import TrainConfig, train_model

POOLINGS = ("mean", "max", "attention", "gated_attention", "transformer")


def _prepare(data_config: SyntheticConfig, seed: int):
    bags = make_synthetic_bags(data_config, seed=seed)
    return split_bags(bags, seed=seed)


def compare_pooling(
    data_config: SyntheticConfig,
    train_config: TrainConfig,
    poolings: tuple[str, ...] = POOLINGS,
    seeds: tuple[int, ...] = (0, 1, 2),
    verbose: bool = True,
) -> dict:
    """Train every pooling operator over several seeds on the same splits.

    One run tells you little: with a few hundred bags, the gap between two operators is
    often smaller than the spread between seeds. Each operator is therefore trained
    once per seed and reported as mean +/- SD, with a bootstrap interval on the pooled
    predictions of the first seed.
    """
    results: dict[str, dict] = {}
    for pooling in poolings:
        runs = []
        for seed in seeds:
            train_bags, val_bags, test_bags = _prepare(data_config, seed)
            model_config = ModelConfig(
                n_features=train_bags[0].instances.shape[-1], pooling=pooling
            )
            out = train_model(
                train_bags, val_bags, test_bags, model_config, replace(train_config, seed=seed)
            )
            runs.append(out)
            if verbose:
                t = out["test"]
                print(
                    f"{pooling:>16s} seed {seed}  AUROC {t['auroc']:.3f}  AP {t['ap']:.3f}  "
                    f"instance {t.get('instance_auroc', float('nan')):.3f}  "
                    f"({out['seconds']:.0f}s, best epoch {out['best_epoch']})"
                )
        first = runs[0]["test"]
        lo, hi = bootstrap_ci(first["labels"], first["scores"], seed=0)
        results[pooling] = {
            "auroc": summarise([r["test"]["auroc"] for r in runs]),
            "ap": summarise([r["test"]["ap"] for r in runs]),
            "brier": summarise([r["test"]["brier"] for r in runs]),
            "instance_auroc": summarise(
                [r["test"].get("instance_auroc", float("nan")) for r in runs]
            ),
            "auroc_ci_seed0": [lo, hi],
            "seconds_per_run": summarise([r["seconds"] for r in runs]),
            "curves": {
                "labels": runs[0]["test"]["labels"].tolist(),
                "scores": runs[0]["test"]["scores"].tolist(),
            },
        }
    return results


def prevalence_sweep(
    data_config: SyntheticConfig,
    train_config: TrainConfig,
    prevalences: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.10),
    poolings: tuple[str, ...] = ("mean", "gated_attention"),
    seeds: tuple[int, ...] = (0, 1),
    verbose: bool = True,
) -> dict:
    """How rare can the abnormal cells get before the signal is lost?

    This is the question that decides whether MIL is worth the complexity. Averaging
    over all cells should fail first, because a population at 1% barely moves a mean;
    attention should hold on longer, because it can concentrate on the cells that
    differ. The sweep measures where each one gives out.
    """
    out: dict[str, dict] = {}
    for pooling in poolings:
        per_prevalence = {}
        for prevalence in prevalences:
            cfg = replace(data_config, prevalence=prevalence)
            aurocs, inst = [], []
            for seed in seeds:
                train_bags, val_bags, test_bags = _prepare(cfg, seed)
                model_config = ModelConfig(
                    n_features=train_bags[0].instances.shape[-1], pooling=pooling
                )
                run = train_model(
                    train_bags, val_bags, test_bags, model_config, replace(train_config, seed=seed)
                )
                aurocs.append(run["test"]["auroc"])
                inst.append(run["test"].get("instance_auroc", float("nan")))
            per_prevalence[str(prevalence)] = {
                "auroc": summarise(aurocs),
                "instance_auroc": summarise(inst),
            }
            if verbose:
                print(
                    f"{pooling:>16s} prevalence {prevalence:5.1%}  AUROC {np.nanmean(aurocs):.3f}"
                )
        out[pooling] = per_prevalence
    return out
