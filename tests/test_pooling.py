"""The two properties that make a model a MIL model."""

from __future__ import annotations

import torch

from milhem.models.mil import MILClassifier, ModelConfig

POOLINGS = ("mean", "max", "attention", "gated_attention", "transformer")


def build(pooling: str) -> MILClassifier:
    torch.manual_seed(0)
    return MILClassifier(ModelConfig(n_features=5, pooling=pooling)).eval()


def test_prediction_does_not_depend_on_cell_order() -> None:
    """Cells come off an analyser in an arbitrary order, so the model must ignore it."""
    for pooling in POOLINGS:
        model = build(pooling)
        bag = torch.randn(1, 30, 5)
        mask = torch.ones(1, 30, dtype=torch.bool)
        with torch.no_grad():
            first, _ = model(bag, mask)
            shuffled, _ = model(bag[:, torch.randperm(30)], mask)
        assert torch.allclose(first, shuffled, atol=1e-5), pooling


def test_padding_does_not_change_the_prediction() -> None:
    """A short bag padded to a longer one must score the same."""
    for pooling in POOLINGS:
        model = build(pooling)
        short = torch.randn(1, 12, 5)
        mask_short = torch.ones(1, 12, dtype=torch.bool)

        padded = torch.cat([short, torch.randn(1, 20, 5)], dim=1)
        mask_padded = torch.zeros(1, 32, dtype=torch.bool)
        mask_padded[:, :12] = True

        with torch.no_grad():
            a, _ = model(short, mask_short)
            b, _ = model(padded, mask_padded)
        assert torch.allclose(a, b, atol=1e-4), pooling


def test_attention_weights_sum_to_one_over_real_instances() -> None:
    for pooling in ("attention", "gated_attention", "transformer"):
        model = build(pooling)
        bag = torch.randn(2, 20, 5)
        mask = torch.ones(2, 20, dtype=torch.bool)
        mask[1, 15:] = False
        with torch.no_grad():
            _, weights = model(bag, mask)
        assert weights is not None
        assert torch.allclose(weights.sum(dim=1), torch.ones(2), atol=1e-5), pooling
        assert float(weights[1, 15:].abs().sum()) == 0.0
