"""A simulated haematology analyser: bags of per-cell measurements.

Why simulate at all when real datasets exist? Because the quantity this repository
cares about most cannot be measured on real data: whether the model's attention lands
on the cells that actually carry the signal. In a simulation the abnormal cells are
known individually, so attention can be scored against the truth, and the prevalence of
those cells can be dialled down until detection fails — which is the question a
haematology lab actually asks of a screening model.

The simulation is deliberately modest. Each cell is a vector of channels standing in
for the kind of measurement a modern analyser records per event (two scatter channels,
a volume and a conductivity channel, and a few fluorescence-like channels). Normal
samples draw cells from four overlapping populations with proportions that themselves
vary between samples; positive samples additionally contain a small population of
blast-like cells whose centre sits partly inside the normal cloud, so the task cannot
be solved by a single threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bags import Bag

#: Population centres in a 6-channel space, loosely patterned on scatter/fluorescence
#: layouts. These are invented numbers, not instrument values.
POPULATIONS: dict[str, np.ndarray] = {
    "lymphocyte": np.array([-1.0, -0.8, -0.9, 0.4, -0.3, -0.2]),
    "monocyte": np.array([0.2, 0.3, 0.5, 0.1, 0.4, 0.0]),
    "neutrophil": np.array([1.0, 0.9, 0.3, -0.4, -0.2, 0.3]),
    "eosinophil": np.array([1.2, 0.2, 0.2, -0.2, 0.9, -0.5]),
}
#: Mean proportions of the normal populations, in the order above.
BASE_MIX = np.array([0.30, 0.08, 0.55, 0.07])
#: Centre of the abnormal (blast-like) population.
BLAST_CENTRE = np.array([-0.2, -0.1, 0.9, 0.9, 0.2, 0.8])

N_CHANNELS = 6


@dataclass
class SyntheticConfig:
    """Knobs for the simulation.

    Attributes:
        n_bags: number of samples to generate.
        bag_size: mean number of cells measured per sample.
        bag_size_jitter: relative spread of the cell count between samples.
        prevalence: fraction of abnormal cells in a positive sample. The default of
            0.02 means a positive sample is 2% blast-like cells — rare enough that a
            mean over all cells barely moves, which is the point of using MIL.
        separation: how far the abnormal population sits from the normal cloud, in
            units of the within-population spread. Lower is harder.
        noise: measurement noise added to every channel.
        positive_fraction: fraction of samples that are positive.
        batch_shift: between-sample instrument drift, added to every cell of a sample.
            Set above zero to make samples heterogeneous, as different analysers or
            different days would be.
    """

    n_bags: int = 600
    bag_size: int = 200
    bag_size_jitter: float = 0.3
    prevalence: float = 0.02
    separation: float = 1.0
    noise: float = 0.35
    positive_fraction: float = 0.5
    batch_shift: float = 0.15


def _draw_cells(centre: np.ndarray, n: int, noise: float, rng: np.random.Generator) -> np.ndarray:
    return centre + rng.normal(0.0, noise, size=(n, centre.shape[0]))


def make_synthetic_bags(config: SyntheticConfig, seed: int = 0) -> list[Bag]:
    """Generate a list of simulated samples.

    Every bag carries ``instance_labels`` marking the abnormal cells. Those labels are
    never shown to a model during training; evaluation uses them to ask whether the
    attention weights found the cells that mattered.
    """
    rng = np.random.default_rng(seed)
    centres = np.stack(list(POPULATIONS.values()))
    blast_centre = BLAST_CENTRE * config.separation
    bags: list[Bag] = []

    for i in range(config.n_bags):
        positive = rng.random() < config.positive_fraction
        n_cells = max(
            20, int(rng.normal(config.bag_size, config.bag_size * config.bag_size_jitter))
        )

        # Per-sample composition and instrument drift: no two samples look alike.
        mix = rng.dirichlet(BASE_MIX * 40)
        drift = rng.normal(0.0, config.batch_shift, size=N_CHANNELS)

        n_abnormal = rng.binomial(n_cells, config.prevalence) if positive else 0
        # A positive sample with zero abnormal cells drawn would be mislabelled, which
        # is a real phenomenon (sampling error at low prevalence) but would make the
        # benchmark ambiguous, so force at least one.
        if positive:
            n_abnormal = max(1, n_abnormal)
        n_normal = n_cells - n_abnormal

        counts = rng.multinomial(n_normal, mix)
        normal = np.concatenate(
            [_draw_cells(centres[k], c, config.noise, rng) for k, c in enumerate(counts) if c > 0]
        )
        parts = [normal]
        labels = [np.zeros(normal.shape[0])]
        if n_abnormal:
            parts.append(_draw_cells(blast_centre, n_abnormal, config.noise, rng))
            labels.append(np.ones(n_abnormal))

        cells = np.concatenate(parts) + drift
        instance_labels = np.concatenate(labels)

        # Shuffle so position carries no information.
        order = rng.permutation(cells.shape[0])
        bags.append(
            Bag(
                instances=cells[order].astype(np.float32),
                label=int(positive),
                instance_labels=instance_labels[order],
                sample_id=f"sim{i:05d}",
                meta={"n_abnormal": int(n_abnormal), "n_cells": int(n_cells)},
            )
        )

    return bags
