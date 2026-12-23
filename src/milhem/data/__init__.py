"""Datasets, all shaped as bags of instances."""

from .bags import Bag, BagDataset, make_loader, pad_collate, split_bags
from .synthetic import SyntheticConfig, make_synthetic_bags

__all__ = [
    "Bag",
    "BagDataset",
    "SyntheticConfig",
    "make_loader",
    "make_synthetic_bags",
    "pad_collate",
    "split_bags",
]
