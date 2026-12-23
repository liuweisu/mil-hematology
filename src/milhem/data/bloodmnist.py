"""Virtual blood samples built from real cell images (BloodMNIST).

BloodMNIST is the blood-cell subset of MedMNIST v2: 17,092 microscope images of single
peripheral-blood cells in 8 classes, taken from the Acevedo et al. dataset collected at
the Hospital Clinic of Barcelona. It is chosen here for three reasons: the cells are
real and expert-annotated, it installs with ``pip install medmnist`` and downloads
itself, and at 28x28 it trains on a laptop CPU, so the results in this repository can
be reproduced by anyone without a GPU.

**What this is not.** BloodMNIST carries no patient identifiers, so there are no real
samples to group cells into. The bags built here are *virtual samples*: a draw of
cells, called positive when it contains at least ``min_positive`` cells of the chosen
target class. That makes a faithful MIL problem with real cell morphology, and it does
not make a clinical claim about any disease. MedMNIST itself states the data is not
intended for clinical use. Treat results as a measure of the method, not of a
diagnosis.

Citations are in CITATIONS.md: Yang et al. for MedMNIST v2 and Acevedo et al. for the
source images.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bags import Bag

#: Class indices as MedMNIST v2 defines them for BloodMNIST.
BLOODMNIST_CLASSES = {
    0: "basophil",
    1: "eosinophil",
    2: "erythroblast",
    3: "immature granulocyte",
    4: "lymphocyte",
    5: "monocyte",
    6: "neutrophil",
    7: "platelet",
}


@dataclass
class BloodMNISTConfig:
    """Settings for turning single cells into virtual samples.

    Attributes:
        target_class: the cell type whose presence makes a sample positive. The default
            is immature granulocytes, whose appearance in peripheral blood is the kind
            of finding a screening model would be asked to flag.
        n_bags: how many virtual samples to build per split.
        bag_size: cells per sample.
        prevalence: fraction of target cells inside a positive sample.
        min_positive: a sample counts as positive from this many target cells.
        size: MedMNIST image edge in pixels (28, 64, 128 or 224).
        as_features: flatten and reduce images to a feature vector with PCA instead of
            keeping pixels, so the same tabular models can be used. Set False to feed
            images to a CNN backbone.
    """

    target_class: int = 3
    n_bags: int = 400
    bag_size: int = 150
    prevalence: float = 0.03
    min_positive: int = 1
    size: int = 28
    as_features: bool = True
    n_components: int = 32


def _load_split(split: str, root: str, size: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        from medmnist import BloodMNIST
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "BloodMNIST needs the optional extra: pip install 'milhem[bloodmnist]'"
        ) from exc

    dataset = BloodMNIST(split=split, download=True, root=root, size=size)
    images = np.asarray(dataset.imgs)
    labels = np.asarray(dataset.labels).reshape(-1)
    return images, labels


def make_bloodmnist_bags(
    config: BloodMNISTConfig,
    split: str = "train",
    root: str = "./data/medmnist",
    seed: int = 0,
    pca: object | None = None,
) -> tuple[list[Bag], object | None]:
    """Build virtual samples from one BloodMNIST split.

    Cells are drawn from the split's own pool, so a cell never appears in two splits
    and there is no leakage between train, validation and test.

    Returns the bags and the fitted PCA (``None`` when ``as_features`` is False), which
    the caller passes back in for the later splits so that every split shares one
    transform fitted on training cells only.
    """
    rng = np.random.default_rng(seed)
    images, labels = _load_split(split, root, config.size)

    target_idx = np.flatnonzero(labels == config.target_class)
    other_idx = np.flatnonzero(labels != config.target_class)
    if target_idx.size == 0:
        raise ValueError(f"no cells of class {config.target_class} in split {split!r}")

    if config.as_features:
        from sklearn.decomposition import PCA

        flat = images.reshape(images.shape[0], -1).astype(np.float32) / 255.0
        if pca is None:
            pca = PCA(n_components=config.n_components, random_state=seed).fit(flat)
        features = pca.transform(flat).astype(np.float32)  # type: ignore[union-attr]
    else:
        features = (images.astype(np.float32) / 255.0).transpose(0, 3, 1, 2)

    bags: list[Bag] = []
    for i in range(config.n_bags):
        positive = bool(rng.random() < 0.5)
        n_target = 0
        if positive:
            n_target = max(
                config.min_positive, int(rng.binomial(config.bag_size, config.prevalence))
            )
        picks = [rng.choice(other_idx, size=config.bag_size - n_target, replace=False)]
        if n_target:
            picks.append(rng.choice(target_idx, size=n_target, replace=False))
        chosen = np.concatenate(picks)
        order = rng.permutation(chosen.shape[0])
        chosen = chosen[order]

        bags.append(
            Bag(
                instances=features[chosen],
                label=int(positive),
                instance_labels=(labels[chosen] == config.target_class).astype(np.float32),
                sample_id=f"{split}{i:05d}",
                meta={"n_target": int(n_target)},
            )
        )

    return bags, pca
