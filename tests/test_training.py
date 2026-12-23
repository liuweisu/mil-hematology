"""End-to-end: the pipeline runs, learns something, and writes its results."""

from __future__ import annotations

from dataclasses import replace

from milhem.cli import main
from milhem.data.bags import split_bags
from milhem.data.synthetic import SyntheticConfig, make_synthetic_bags
from milhem.models.mil import ModelConfig
from milhem.train import TrainConfig, train_model

FAST_DATA = SyntheticConfig(n_bags=160, bag_size=60, prevalence=0.08)
FAST_TRAIN = TrainConfig(epochs=12, batch_size=16, patience=5, device="cpu")


def test_attention_mil_beats_chance_on_an_easy_setting() -> None:
    bags = make_synthetic_bags(FAST_DATA, seed=0)
    train_bags, val_bags, test_bags = split_bags(bags, seed=0)
    run = train_model(
        train_bags,
        val_bags,
        test_bags,
        ModelConfig(n_features=6, pooling="gated_attention"),
        FAST_TRAIN,
    )
    assert run["test"]["auroc"] > 0.75
    assert 0.0 <= run["test"]["brier"] <= 1.0


def test_every_pooling_operator_trains() -> None:
    bags = make_synthetic_bags(replace(FAST_DATA, n_bags=80), seed=0)
    train_bags, val_bags, test_bags = split_bags(bags, seed=0)
    for pooling in ("mean", "max", "attention", "gated_attention", "transformer"):
        run = train_model(
            train_bags,
            val_bags,
            test_bags,
            ModelConfig(n_features=6, pooling=pooling),
            replace(FAST_TRAIN, epochs=2),
        )
        assert run["test"]["scores"].shape[0] == len(test_bags)


def test_cli_fast_path_writes_results(tmp_path) -> None:
    code = main(
        ["--fast", "--no-figures", "--out", str(tmp_path), "train", "--pooling", "attention"]
    )
    assert code == 0
    assert (tmp_path / "train_attention.json").exists()
