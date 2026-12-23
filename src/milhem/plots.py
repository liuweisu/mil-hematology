"""Figures for the README, drawn from saved results rather than from memory."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

INK = "#111111"
ACCENT = "#C00A35"
GREYS = ["#111111", "#555555", "#888888", "#aaaaaa", "#c9c9c9"]


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e8e8e8", linewidth=0.8)
    ax.set_axisbelow(True)


def pooling_bar(results: dict, path: str | Path) -> None:
    """Bag AUROC and instance localisation AUROC per pooling operator."""
    names = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    keys = ("auroc", "instance_auroc")
    titles = ("Sample-level AUROC", "Attention on the right cells (instance AUROC)")
    for ax, key, title in zip(axes, keys, titles, strict=True):
        means = [results[n][key]["mean"] for n in names]
        errs = [results[n][key]["std"] for n in names]
        colours = [ACCENT if "attention" in n else GREYS[1] for n in names]
        bars = ax.bar(range(len(names)), means, yerr=errs, capsize=4, color=colours)
        ax.set_xticks(range(len(names)), [n.replace("_", "\n") for n in names], fontsize=9)
        ax.axhline(0.5, color="#999", linestyle="--", linewidth=1)
        ax.set_ylim(0.4, 1.02)
        ax.set_title(title, fontsize=11, loc="left")
        _style(ax)
        for bar, mean in zip(bars, means, strict=False):
            if not np.isnan(mean):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    mean + 0.015,
                    f"{mean:.2f}",
                    ha="center",
                    fontsize=9,
                )
    fig.suptitle(
        "Pooling operators on simulated blood samples (mean ± SD over 3 seeds)",
        fontsize=12,
        x=0.02,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def roc_panel(results: dict, path: str | Path) -> None:
    """ROC curves of the first seed, one line per pooling operator."""
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for i, (name, res) in enumerate(results.items()):
        labels = np.array(res["curves"]["labels"])
        scores = np.array(res["curves"]["scores"])
        fpr, tpr, _ = roc_curve(labels, scores)
        ax.plot(
            fpr,
            tpr,
            label=f"{name} ({res['auroc']['mean']:.2f})",
            color=ACCENT if "attention" in name else GREYS[min(i, 4)],
            linewidth=2 if "attention" in name else 1.4,
        )
    ax.plot([0, 1], [0, 1], color="#bbb", linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC, held-out samples", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def prevalence_curve(sweep: dict, path: str | Path) -> None:
    """AUROC against the prevalence of abnormal cells."""
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    markers = {"mean": "s", "max": "^", "gated_attention": "o", "attention": "o"}
    styles = {"mean": ":", "max": "--"}
    greys = iter(GREYS)
    for pooling, series in sweep.items():
        xs = sorted(float(p) for p in series)
        ys = [series[str(x)]["auroc"]["mean"] for x in xs]
        es = [series[str(x)]["auroc"]["std"] for x in xs]
        attention = "attention" in pooling
        ax.errorbar(
            [x * 100 for x in xs],
            ys,
            yerr=es,
            marker=markers.get(pooling, "o"),
            capsize=3,
            linestyle="-" if attention else styles.get(pooling, "--"),
            color=ACCENT if attention else next(greys),
            linewidth=2.2 if attention else 1.5,
            label=pooling.replace("_", " "),
        )
    ax.axhline(0.5, color="#999", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ticks = sorted({float(p) * 100 for series in sweep.values() for p in series})
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Abnormal cells in a positive sample (%)")
    ax.set_ylabel("Sample-level AUROC")
    ax.set_title("How rare can the abnormal cells get?", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def attention_scatter(bag, scores: np.ndarray, path: str | Path) -> None:
    """One sample's cells in two channels, sized by the attention they received."""
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    cells = bag.instances
    abnormal = bag.instance_labels.astype(bool)
    weight = scores / (np.nanmax(scores) + 1e-9)
    ax.scatter(
        cells[~abnormal, 0],
        cells[~abnormal, 2],
        s=8 + 120 * weight[~abnormal],
        color=GREYS[2],
        alpha=0.65,
        linewidths=0,
        label="normal cells",
    )
    ax.scatter(
        cells[abnormal, 0],
        cells[abnormal, 2],
        s=8 + 120 * weight[abnormal],
        color=ACCENT,
        alpha=0.95,
        linewidths=0,
        label="abnormal cells",
    )
    ax.set_xlabel("channel 1 (scatter-like)")
    ax.set_ylabel("channel 3 (scatter-like)")
    ax.set_title("One positive sample: marker size is attention", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
