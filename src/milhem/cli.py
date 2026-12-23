"""Command line: ``milhem train|compare|sweep|bloodmnist``."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from .data.bags import split_bags
from .data.synthetic import SyntheticConfig, make_synthetic_bags
from .experiments import compare_pooling, prevalence_sweep
from .metrics import bootstrap_ci
from .models.mil import ModelConfig
from .train import TrainConfig, train_model
from .utils import write_json


def _load_config(path: str | None) -> dict:
    if not path:
        return {}
    return yaml.safe_load(Path(path).read_text()) or {}


def _configs(args) -> tuple[SyntheticConfig, TrainConfig]:
    raw = _load_config(args.config)
    data = SyntheticConfig(**raw.get("data", {}))
    train = TrainConfig(**raw.get("train", {}))
    if args.fast:
        data = replace(data, n_bags=min(data.n_bags, 120), bag_size=min(data.bag_size, 60))
        train = replace(train, epochs=min(train.epochs, 4), patience=2)
    if getattr(args, "seed", None) is not None:
        train = replace(train, seed=args.seed)
    return data, train


def cmd_train(args) -> None:
    data_config, train_config = _configs(args)
    bags = make_synthetic_bags(data_config, seed=train_config.seed)
    train_bags, val_bags, test_bags = split_bags(bags, seed=train_config.seed)
    model_config = ModelConfig(n_features=train_bags[0].instances.shape[-1], pooling=args.pooling)

    run = train_model(train_bags, val_bags, test_bags, model_config, train_config, verbose=True)
    test = run["test"]
    lo, hi = bootstrap_ci(test["labels"], test["scores"])
    print(
        f"\ntest AUROC {test['auroc']:.3f} (95% CI {lo:.3f}-{hi:.3f})  AP {test['ap']:.3f}  "
        f"Brier {test['brier']:.3f}  instance AUROC "
        f"{test.get('instance_auroc', float('nan')):.3f}"
    )
    write_json(
        Path(args.out) / f"train_{args.pooling}.json",
        {
            "metrics": {k: v for k, v in test.items() if isinstance(v, float)},
            "auroc_ci": [lo, hi],
            "best_epoch": run["best_epoch"],
            "history": run["history"],
            "config": run["config"],
        },
    )


def cmd_compare(args) -> None:
    data_config, train_config = _configs(args)
    seeds = tuple(range(args.seeds))
    results = compare_pooling(data_config, train_config, seeds=seeds)
    out = Path(args.out)
    write_json(out / "pooling_comparison.json", results)

    if not args.no_figures:
        from . import plots

        figures = Path(args.figures)
        figures.mkdir(parents=True, exist_ok=True)
        plots.pooling_bar(results, figures / "pooling_comparison.png")
        plots.roc_panel(results, figures / "roc.png")
    print(f"\nwritten to {out / 'pooling_comparison.json'}")


def cmd_sweep(args) -> None:
    data_config, train_config = _configs(args)
    sweep = prevalence_sweep(
        data_config,
        train_config,
        poolings=tuple(p.strip() for p in args.poolings.split(",")),
        seeds=tuple(range(args.seeds)),
    )
    out = Path(args.out)
    write_json(out / "prevalence_sweep.json", sweep)
    if not args.no_figures:
        from . import plots

        figures = Path(args.figures)
        figures.mkdir(parents=True, exist_ok=True)
        plots.prevalence_curve(sweep, figures / "prevalence.png")
    print(f"\nwritten to {out / 'prevalence_sweep.json'}")


def cmd_bloodmnist(args) -> None:
    """Train on virtual samples of real BloodMNIST cells (downloads on first run)."""
    from .data.bloodmnist import BloodMNISTConfig, make_bloodmnist_bags

    _, train_config = _configs(args)
    cfg = BloodMNISTConfig(
        target_class=args.target_class,
        n_bags=args.n_bags,
        bag_size=args.bag_size,
        prevalence=args.prevalence,
    )
    # One PCA, fitted on training cells only, reused for the later splits.
    train_bags, pca = make_bloodmnist_bags(cfg, "train", args.root, seed=train_config.seed)
    val_cfg = replace(cfg, n_bags=max(40, cfg.n_bags // 4))
    val_bags, _ = make_bloodmnist_bags(val_cfg, "val", args.root, train_config.seed + 1, pca)
    test_bags, _ = make_bloodmnist_bags(val_cfg, "test", args.root, train_config.seed + 2, pca)

    model_config = ModelConfig(n_features=train_bags[0].instances.shape[-1], pooling=args.pooling)
    run = train_model(train_bags, val_bags, test_bags, model_config, train_config, verbose=True)
    test = run["test"]
    lo, hi = bootstrap_ci(test["labels"], test["scores"])
    print(
        f"\nBloodMNIST virtual samples, target = "
        f"{args.target_class}, prevalence {args.prevalence:.1%}\n"
        f"test AUROC {test['auroc']:.3f} (95% CI {lo:.3f}-{hi:.3f})  AP {test['ap']:.3f}  "
        f"instance AUROC {test.get('instance_auroc', float('nan')):.3f}"
    )
    write_json(
        Path(args.out) / f"bloodmnist_{args.pooling}.json",
        {
            "metrics": {k: v for k, v in test.items() if isinstance(v, float)},
            "auroc_ci": [lo, hi],
            "config": {**run["config"], "data": vars(cfg)},
        },
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="milhem", description=__doc__)
    parser.add_argument("--config", help="YAML file with data: and train: sections")
    parser.add_argument("--out", default="results", help="where JSON results are written")
    parser.add_argument("--figures", default="docs/figures", help="where figures are written")
    parser.add_argument("--fast", action="store_true", help="tiny run, for CI and smoke tests")
    parser.add_argument("--no-figures", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train one model on simulated samples")
    train.add_argument("--pooling", default="gated_attention")
    train.add_argument("--seed", type=int, default=None)
    train.set_defaults(func=cmd_train)

    compare = sub.add_parser("compare", help="compare every pooling operator over seeds")
    compare.add_argument("--seeds", type=int, default=3)
    compare.add_argument("--seed", type=int, default=None)
    compare.set_defaults(func=cmd_compare)

    sweep = sub.add_parser("sweep", help="vary the prevalence of abnormal cells")
    sweep.add_argument("--seeds", type=int, default=2)
    sweep.add_argument(
        "--poolings",
        default="mean,max,gated_attention",
        help="comma-separated pooling operators to sweep",
    )
    sweep.add_argument("--seed", type=int, default=None)
    sweep.set_defaults(func=cmd_sweep)

    blood = sub.add_parser("bloodmnist", help="train on virtual samples of real cells")
    blood.add_argument("--pooling", default="gated_attention")
    blood.add_argument("--target-class", type=int, default=3, dest="target_class")
    blood.add_argument("--n-bags", type=int, default=400, dest="n_bags")
    blood.add_argument("--bag-size", type=int, default=150, dest="bag_size")
    blood.add_argument("--prevalence", type=float, default=0.03)
    blood.add_argument("--root", default="./data/medmnist")
    blood.add_argument("--seed", type=int, default=None)
    blood.set_defaults(func=cmd_bloodmnist)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    np.seterr(all="ignore")
    args.func(args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
