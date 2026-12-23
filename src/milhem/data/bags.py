"""The bag container, batching, and splits that keep a sample's cells together."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class Bag:
    """One sample: a set of instances with a single label.

    Attributes:
        instances: ``(n_instances, n_features)`` for tabular cells, or
            ``(n_instances, C, H, W)`` for cell images.
        label: the sample-level label, the only label a model is trained on.
        instance_labels: per-instance ground truth where it exists. It is never used
            for training — it is held out so that attention can be scored against it
            (see :func:`milhem.metrics.instance_localisation_auroc`). ``None`` for real
            data where the truth is unknown.
        sample_id: identifier used to keep one sample inside one split.
    """

    instances: np.ndarray
    label: int
    instance_labels: np.ndarray | None = None
    sample_id: str = ""
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.instances.shape[0])


class BagDataset(Dataset):
    """A list of bags, served as tensors."""

    def __init__(self, bags: Sequence[Bag]) -> None:
        self.bags = list(bags)

    def __len__(self) -> int:
        return len(self.bags)

    def __getitem__(self, idx: int) -> dict:
        bag = self.bags[idx]
        item = {
            "instances": torch.as_tensor(bag.instances, dtype=torch.float32),
            "label": torch.tensor(float(bag.label)),
            "sample_id": bag.sample_id,
        }
        if bag.instance_labels is not None:
            item["instance_labels"] = torch.as_tensor(bag.instance_labels, dtype=torch.float32)
        return item

    @property
    def n_features(self) -> int:
        return int(self.bags[0].instances.shape[-1])

    @property
    def labels(self) -> np.ndarray:
        return np.array([b.label for b in self.bags])


def pad_collate(batch: list[dict]) -> dict:
    """Pad a batch of variable-length bags and return a mask.

    Samples hold different numbers of cells, so bags are padded to the longest bag in
    the batch and a boolean mask marks the real instances. Every pooling operator in
    :mod:`milhem.models.pooling` consumes that mask, so padding can never contribute to
    a prediction.
    """
    sizes = [item["instances"].shape[0] for item in batch]
    longest = max(sizes)
    first = batch[0]["instances"]
    shape = (len(batch), longest, *first.shape[1:])

    instances = torch.zeros(shape, dtype=torch.float32)
    mask = torch.zeros(len(batch), longest, dtype=torch.bool)
    inst_labels = torch.full((len(batch), longest), float("nan"))

    for i, item in enumerate(batch):
        n = item["instances"].shape[0]
        instances[i, :n] = item["instances"]
        mask[i, :n] = True
        if "instance_labels" in item:
            inst_labels[i, :n] = item["instance_labels"]

    out = {
        "instances": instances,
        "mask": mask,
        "label": torch.stack([item["label"] for item in batch]),
        "sample_id": [item["sample_id"] for item in batch],
    }
    if "instance_labels" in batch[0]:
        out["instance_labels"] = inst_labels
    return out


def make_loader(dataset: BagDataset, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=pad_collate,
        generator=generator if shuffle else None,
        num_workers=0,
    )


def split_bags(
    bags: Sequence[Bag],
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 0,
) -> tuple[list[Bag], list[Bag], list[Bag]]:
    """Split into train/validation/test, stratified by label and grouped by sample.

    Grouping matters: when several bags come from one patient or one source slide,
    putting some in train and some in test leaks information and flatters the score.
    Bags that share a ``sample_id`` prefix before ``"::"`` are treated as one group and
    always land in the same split.
    """
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must sum to 1, got {fractions}")

    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = {}
    for i, bag in enumerate(bags):
        key = bag.sample_id.split("::")[0] or str(i)
        groups.setdefault(key, []).append(i)

    # Stratify on the group's majority label so rare positives are spread across splits.
    by_label: dict[int, list[str]] = {}
    for key, idx in groups.items():
        label = int(round(float(np.mean([bags[i].label for i in idx]))))
        by_label.setdefault(label, []).append(key)

    chosen: tuple[list[int], list[int], list[int]] = ([], [], [])
    for keys in by_label.values():
        keys = sorted(keys)
        rng.shuffle(keys)
        n = len(keys)
        cut_train = int(round(fractions[0] * n))
        cut_val = cut_train + int(round(fractions[1] * n))
        chunks = (keys[:cut_train], keys[cut_train:cut_val], keys[cut_val:])
        for part, chunk in zip(chosen, chunks, strict=True):
            for key in chunk:
                part.extend(groups[key])

    return tuple([bags[i] for i in sorted(part)] for part in chosen)  # type: ignore[return-value]
