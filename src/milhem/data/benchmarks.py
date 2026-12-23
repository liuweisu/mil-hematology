"""The classic tabular MIL benchmarks (MUSK1, MUSK2, Fox, Tiger, Elephant).

These are the datasets every MIL paper since Dietterich et al. (1997) reports, so they
are the only way to check that an attention-MIL implementation behaves like the
published one rather than merely producing plausible numbers on data of its own. A bag
in MUSK is a molecule and an instance is one of its conformations; a bag in
Fox/Tiger/Elephant is an image and an instance is a segment of it.

The files are not redistributed here. ``load_benchmark`` reads a local copy in the
sparse ``.svm``-style layout used by the common mirrors, and says where to get one if
it is absent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .bags import Bag

BENCHMARKS = ("musk1", "musk2", "fox", "tiger", "elephant")

_MISSING = """\
{name} was not found at {path}.

These benchmarks are not redistributed with this repository. Download a copy (for
example from the MIL data pages linked in CITATIONS.md), place it at that path as a
CSV with columns: bag_id,instance_label,f1,...,fn — and re-run. Every other dataset in
this repository downloads or generates itself, so you can skip this one entirely.
"""


def load_benchmark(name: str, root: str | Path = "./data/mil_benchmarks") -> list[Bag]:
    """Load one benchmark from a local CSV copy.

    Raises:
        FileNotFoundError: with instructions, when the file is not present.
    """
    if name not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {name!r}, expected one of {BENCHMARKS}")

    path = Path(root) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(_MISSING.format(name=name, path=path))

    raw = np.genfromtxt(path, delimiter=",", names=True)
    columns = list(raw.dtype.names or ())
    feature_cols = [c for c in columns if c not in ("bag_id", "instance_label")]

    bags: list[Bag] = []
    bag_ids = np.asarray(raw["bag_id"])
    for bag_id in np.unique(bag_ids):
        rows = bag_ids == bag_id
        features = np.column_stack([np.asarray(raw[c])[rows] for c in feature_cols])
        inst = np.asarray(raw["instance_label"])[rows]
        bags.append(
            Bag(
                instances=features.astype(np.float32),
                label=int(inst.max() > 0),
                instance_labels=(inst > 0).astype(np.float32),
                sample_id=f"{name}{int(bag_id):05d}",
            )
        )
    return bags
