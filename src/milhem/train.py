"""Training and evaluation loops."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data.bags import BagDataset, make_loader
from .metrics import bag_metrics, instance_localisation_auroc
from .models.mil import MILClassifier, ModelConfig
from .utils import pick_device, set_seed


@dataclass
class TrainConfig:
    """Optimisation settings.

    Attributes:
        epochs: maximum passes over the training bags.
        batch_size: bags per step, not cells per step.
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        patience: stop when validation AUROC has not improved for this many epochs.
        seed: seeds data order, initialisation and the split.
        device: auto, cpu, cuda or mps.
        grad_clip: gradient-norm clip; attention pooling can spike early in training.
    """

    epochs: int = 40
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    seed: int = 0
    device: str = "auto"
    grad_clip: float = 5.0


@torch.no_grad()
def evaluate(
    model: MILClassifier, loader: DataLoader, device: torch.device, collect_instances: bool = False
) -> dict:
    """Score a loader and return metrics plus raw predictions."""
    model.eval()
    labels: list[float] = []
    scores: list[float] = []
    inst_labels: list[np.ndarray] = []
    inst_scores: list[np.ndarray] = []

    for batch in loader:
        instances = batch["instances"].to(device)
        mask = batch["mask"].to(device)
        logits, weights = model(instances, mask)
        probs = torch.sigmoid(logits)
        labels.extend(batch["label"].tolist())
        scores.extend(probs.detach().cpu().tolist())

        if collect_instances and "instance_labels" in batch:
            if weights is None:
                weights = model.instance_scores(instances, mask)
            w = weights.detach().cpu().numpy()
            il = batch["instance_labels"].numpy()
            m = batch["mask"].numpy()
            for row in range(w.shape[0]):
                keep = m[row]
                inst_labels.append(il[row][keep])
                inst_scores.append(w[row][keep])

    out = {
        "labels": np.array(labels),
        "scores": np.array(scores),
        **bag_metrics(np.array(labels), np.array(scores)),
    }
    if collect_instances and inst_labels:
        out["instance_auroc"] = instance_localisation_auroc(inst_labels, inst_scores)
    return out


def train_model(
    train_bags,
    val_bags,
    test_bags,
    model_config: ModelConfig,
    train_config: TrainConfig,
    verbose: bool = False,
) -> dict:
    """Train one model and return its test metrics and training history.

    Model selection is by validation AUROC; the test split is read once, at the end,
    with the restored best weights.
    """
    set_seed(train_config.seed)
    device = pick_device(train_config.device)

    train_ds, val_ds, test_ds = (BagDataset(b) for b in (train_bags, val_bags, test_bags))
    train_loader = make_loader(train_ds, train_config.batch_size, True, train_config.seed)
    val_loader = make_loader(val_ds, train_config.batch_size, False)
    test_loader = make_loader(test_ds, train_config.batch_size, False)

    model = MILClassifier(model_config).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=train_config.lr, weight_decay=train_config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=train_config.epochs)

    # Class imbalance is handled in the loss rather than by resampling bags, so that
    # every sample is seen once per epoch.
    positives = float(train_ds.labels.sum())
    negatives = float(len(train_ds) - positives)
    pos_weight = torch.tensor([negatives / max(positives, 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best = {"auroc": -np.inf, "epoch": -1, "state": None}
    history: list[dict] = []
    started = time.time()

    for epoch in range(train_config.epochs):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            instances = batch["instances"].to(device)
            mask = batch["mask"].to(device)
            target = batch["label"].to(device)

            optimiser.zero_grad(set_to_none=True)
            logits, _ = model(instances, mask)
            loss = criterion(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
            optimiser.step()
            epoch_loss += float(loss.item()) * instances.shape[0]
        scheduler.step()

        val = evaluate(model, val_loader, device)
        history.append(
            {"epoch": epoch, "loss": epoch_loss / len(train_ds), "val_auroc": val["auroc"]}
        )
        if verbose:
            print(f"epoch {epoch:3d}  loss {history[-1]['loss']:.4f}  val AUROC {val['auroc']:.3f}")

        if val["auroc"] > best["auroc"]:
            best = {
                "auroc": val["auroc"],
                "epoch": epoch,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
        elif epoch - best["epoch"] >= train_config.patience:
            break

    if best["state"] is not None:
        model.load_state_dict(best["state"])

    test = evaluate(model, test_loader, device, collect_instances=True)
    return {
        "model": model,
        "test": test,
        "history": history,
        "best_epoch": best["epoch"],
        "val_auroc": best["auroc"],
        "seconds": time.time() - started,
        "config": {"model": asdict(model_config), "train": asdict(train_config)},
    }
