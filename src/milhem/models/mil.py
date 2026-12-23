"""The MIL classifier: per-instance encoder, pooling, sample-level head."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .pooling import build_pooling


@dataclass
class ModelConfig:
    """Architecture settings.

    Attributes:
        n_features: input channels per instance.
        hidden: width of the instance encoder.
        embedding: instance embedding size that pooling runs on.
        pooling: one of mean, max, attention, gated_attention, transformer.
        dropout: dropout inside the encoder.
        n_classes: 1 for binary (a single logit with BCE).
    """

    n_features: int
    hidden: int = 128
    embedding: int = 64
    pooling: str = "gated_attention"
    dropout: float = 0.1
    n_classes: int = 1


class MILClassifier(nn.Module):
    """Encode each cell, pool the bag, classify the sample.

    The encoder is shared across instances, so the model is unchanged by how many cells
    a sample happens to contain — important when one sample has 80 cells and another
    has 400.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = nn.Sequential(
            nn.Linear(config.n_features, config.hidden),
            nn.LayerNorm(config.hidden),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden, config.embedding),
            nn.LayerNorm(config.embedding),
            nn.ReLU(),
        )
        pool_kwargs = {}
        if config.pooling == "transformer":
            pool_kwargs = {"heads": 4, "layers": 1, "dropout": config.dropout}
        self.pooling = build_pooling(config.pooling, config.embedding, **pool_kwargs)
        self.head = nn.Linear(config.embedding, config.n_classes)

    def forward(
        self, instances: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return ``(logits, attention_weights)``; weights are ``None`` for mean/max."""
        embedded = self.encoder(instances)
        embedded = embedded * mask.unsqueeze(-1)
        pooled, weights = self.pooling(embedded, mask)
        logits = self.head(pooled).squeeze(-1)
        return logits, weights

    @torch.no_grad()
    def instance_scores(self, instances: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Per-instance evidence, for ranking cells inside a sample.

        Attention models report their attention weights. Mean and max pooling have no
        attention, so each instance is scored by passing it through the head alone,
        which is the closest equivalent and keeps the comparison honest.
        """
        embedded = self.encoder(instances) * mask.unsqueeze(-1)
        _, weights = self.pooling(embedded, mask)
        if weights is not None:
            return weights
        return self.head(embedded).squeeze(-1).masked_fill(~mask, float("nan"))
