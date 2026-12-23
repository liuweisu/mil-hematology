"""Pooling operators: how a set of cells becomes one sample-level vector.

Every operator here is permutation-invariant (the order cells came off the analyser
must not change the prediction) and mask-aware (padding must not contribute). Those
two properties are what make a model a MIL model rather than a classifier that happens
to see several rows.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e4


class Pooling(nn.Module):
    """Base class. Subclasses return the pooled vector and, where defined, weights."""

    returns_weights: bool = False

    def forward(
        self, features: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        raise NotImplementedError


class MeanPool(Pooling):
    """Average over instances — the non-MIL baseline.

    This is what taking a summary statistic over all cells amounts to, and it is the
    baseline a MIL model has to beat to justify itself: at a prevalence of a few
    percent, averaging dilutes the abnormal cells into the normal cloud.
    """

    def forward(self, features, mask):
        counts = mask.sum(dim=1, keepdim=True).clamp(min=1)
        pooled = (features * mask.unsqueeze(-1)).sum(dim=1) / counts
        return pooled, None


class MaxPool(Pooling):
    """Element-wise maximum over instances."""

    def forward(self, features, mask):
        filled = features.masked_fill(~mask.unsqueeze(-1), NEG_INF)
        return filled.max(dim=1).values, None


class AttentionPool(Pooling):
    """Attention pooling of Ilse, Tomczak and Welling (2018), arXiv:1802.04712.

    A small network scores each instance, the scores are softmaxed over the bag, and
    the bag vector is the weighted sum. The weights are the reason to prefer this over
    max pooling in a clinical setting: they say which cells drove the call, so a
    haematologist can look at those cells.
    """

    returns_weights = True

    def __init__(self, in_features: int, hidden: int = 128, gated: bool = False) -> None:
        super().__init__()
        self.gated = gated
        self.v = nn.Sequential(nn.Linear(in_features, hidden), nn.Tanh())
        self.u = nn.Sequential(nn.Linear(in_features, hidden), nn.Sigmoid()) if gated else None
        self.w = nn.Linear(hidden, 1)

    def forward(self, features, mask):
        hidden = self.v(features)
        if self.u is not None:
            hidden = hidden * self.u(features)
        scores = self.w(hidden).squeeze(-1)
        scores = scores.masked_fill(~mask, NEG_INF)
        weights = torch.softmax(scores, dim=1) * mask
        pooled = torch.bmm(weights.unsqueeze(1), features).squeeze(1)
        return pooled, weights


class TransformerPool(Pooling):
    """Self-attention between instances, then attention pooling.

    Mean, max and attention pooling all treat cells as independent. A transformer layer
    lets cells inform each other first, which is what the ``att_trans`` mode of MONAI's
    ``MILModel`` does and what the TransMIL line of work argues for: the meaning of one
    abnormal cell depends on the population around it.
    """

    returns_weights = True

    def __init__(self, in_features: int, heads: int = 4, layers: int = 1, dropout: float = 0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=in_features,
            nhead=heads,
            dim_feedforward=in_features * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.head = AttentionPool(in_features)

    def forward(self, features, mask):
        encoded = self.encoder(features, src_key_padding_mask=~mask)
        encoded = torch.nan_to_num(encoded)
        return self.head(encoded, mask)


def build_pooling(name: str, in_features: int, **kwargs) -> Pooling:
    name = name.lower()
    if name == "mean":
        return MeanPool()
    if name == "max":
        return MaxPool()
    if name == "attention":
        return AttentionPool(in_features, **kwargs)
    if name == "gated_attention":
        return AttentionPool(in_features, gated=True, **kwargs)
    if name == "transformer":
        return TransformerPool(in_features, **kwargs)
    raise ValueError(
        f"unknown pooling {name!r}; expected mean, max, attention, gated_attention or transformer"
    )


__all__ = [
    "AttentionPool",
    "MaxPool",
    "MeanPool",
    "Pooling",
    "TransformerPool",
    "build_pooling",
    "F",
]
