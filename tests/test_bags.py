"""Batching and splitting: the places where leakage and padding bugs hide."""

from __future__ import annotations

import numpy as np
import pytest

from milhem.data.bags import Bag, BagDataset, pad_collate, split_bags


def make_bag(n_instances: int, label: int, sample_id: str) -> Bag:
    rng = np.random.default_rng(abs(hash(sample_id)) % 2**32)
    return Bag(
        instances=rng.normal(size=(n_instances, 4)).astype(np.float32),
        label=label,
        instance_labels=np.zeros(n_instances, dtype=np.float32),
        sample_id=sample_id,
    )


def test_pad_collate_marks_real_instances() -> None:
    batch = [BagDataset([make_bag(n, 1, f"s{n}")])[0] for n in (3, 7, 5)]
    out = pad_collate(batch)
    assert out["instances"].shape == (3, 7, 4)
    assert out["mask"].sum(dim=1).tolist() == [3, 7, 5]
    # Padding must be exactly zero, so a model that ignores the mask fails loudly
    # rather than quietly learning from noise.
    assert out["instances"][0, 3:].abs().sum() == 0


def test_split_keeps_a_sample_in_one_split() -> None:
    bags = [make_bag(5, i % 2, f"patient{i % 10}::bag{i}") for i in range(60)]
    train, val, test = split_bags(bags, seed=0)

    def patients(part):
        return {b.sample_id.split("::")[0] for b in part}

    assert not patients(train) & patients(val)
    assert not patients(train) & patients(test)
    assert not patients(val) & patients(test)
    assert len(train) + len(val) + len(test) == len(bags)


def test_split_is_stratified_and_reproducible() -> None:
    bags = [make_bag(5, i % 2, f"s{i}") for i in range(100)]
    first = split_bags(bags, seed=3)
    second = split_bags(bags, seed=3)
    assert [b.sample_id for b in first[0]] == [b.sample_id for b in second[0]]
    for part in first:
        labels = np.array([b.label for b in part])
        assert 0.3 < labels.mean() < 0.7


def test_split_rejects_fractions_that_do_not_sum_to_one() -> None:
    with pytest.raises(ValueError):
        split_bags([make_bag(3, 0, "a")], fractions=(0.5, 0.3, 0.3))
