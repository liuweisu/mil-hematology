"""Draw one positive sample with its cells sized by the attention they received.

Run: python scripts/attention_example.py
Writes docs/figures/attention_example.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from milhem.data.bags import BagDataset, pad_collate, split_bags
from milhem.data.synthetic import SyntheticConfig, make_synthetic_bags
from milhem.models.mil import ModelConfig
from milhem.plots import attention_scatter
from milhem.train import TrainConfig, train_model


def main() -> int:
    raw = yaml.safe_load(Path("configs/synthetic_default.yaml").read_text())
    data_config = SyntheticConfig(**raw["data"])
    train_config = TrainConfig(**raw["train"])

    bags = make_synthetic_bags(data_config, seed=0)
    train_bags, val_bags, test_bags = split_bags(bags, seed=0)
    run = train_model(
        train_bags,
        val_bags,
        test_bags,
        ModelConfig(n_features=train_bags[0].instances.shape[-1], pooling="gated_attention"),
        train_config,
    )
    model = run["model"]

    # The positive test sample holding the most abnormal cells, so the picture is legible.
    positives = [b for b in test_bags if b.label == 1]
    bag = max(positives, key=lambda b: b.meta["n_abnormal"])

    batch = pad_collate([BagDataset([bag])[0]])
    with torch.no_grad():
        weights = model.instance_scores(batch["instances"], batch["mask"])[0].numpy()

    out = Path("docs/figures/attention_example.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    attention_scatter(bag, weights, out)

    abnormal = bag.instance_labels.astype(bool)
    rank = np.argsort(-weights)
    top = int(abnormal[rank[: int(abnormal.sum())]].sum())
    print(
        f"sample {bag.sample_id}: {int(abnormal.sum())} abnormal of {len(bag)} cells; "
        f"{top} of them are in the model's top-{int(abnormal.sum())} attention weights"
    )
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
