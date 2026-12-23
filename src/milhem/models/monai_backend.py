"""Optional MONAI backend, for bags of cell images rather than feature vectors.

MONAI ships a MIL model used in its PANDA pathology tutorial
(``monai.networks.nets.milmodel.MILModel``, Apache 2.0), which wraps a torchvision CNN
backbone and offers the pooling modes ``mean``, ``max``, ``att``, ``att_trans`` and
``att_trans_pyramid``. It expects bags shaped ``[B, N, C, H, W]``.

It is wrapped rather than copied so that the image track of this repository rests on a
maintained implementation, and so the comparison between the pooling operators here and
a widely used reference is like for like. The dependency is optional: nothing else in
the repository imports MONAI.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MonaiMIL(nn.Module):
    """Thin adapter giving MONAI's ``MILModel`` this repository's call signature.

    Args:
        num_classes: output classes (1 for binary with BCE).
        mil_mode: one of mean, max, att, att_trans, att_trans_pyramid.
        backbone: torchvision model name; MONAI defaults to ResNet50.
        pretrained: load ImageNet weights into the backbone.
    """

    def __init__(
        self,
        num_classes: int = 1,
        mil_mode: str = "att",
        backbone: str | None = "resnet18",
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        try:
            from monai.networks.nets import milmodel
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError("install the extra: pip install 'milhem[monai]'") from exc

        self.model = milmodel.MILModel(
            num_classes=num_classes,
            mil_mode=mil_mode,
            backbone=backbone,
            pretrained=pretrained,
        )

    def forward(
        self, instances: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, None]:
        """Run a batch of image bags.

        MONAI's model takes no mask, so bags in one batch must hold the same number of
        instances. The loaders in this repository draw fixed-size image bags for that
        reason; variable-size bags belong on the tabular track.
        """
        if instances.ndim != 5:
            raise ValueError(f"expected [B, N, C, H, W], got shape {tuple(instances.shape)}")
        if mask is not None and not bool(mask.all()):
            raise ValueError("the MONAI backend needs equal-sized bags: no padding allowed")
        return self.model(instances).squeeze(-1), None
