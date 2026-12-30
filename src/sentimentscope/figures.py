"""Draw the README figures from the dataset, the saved runs and the included model.

Scores the full test set for the confusion matrix, which takes a few minutes on a CPU.
"""

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from sentimentscope.data import download, encode, load_reviews
from sentimentscope.predict import MODEL
from sentimentscope.report import BLUE, GRID, INK, MUTED
from sentimentscope.train import load_checkpoint, predict_probabilities

GRAY, LIGHT_BLUE = "#8a8985", "#8bbcf0"
OUT = Path("results")


def style(ax, xlabel, ylabel="", grid="y"):
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(length=0, labelcolor=MUTED)
    ax.spines[:].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)


def review_lengths(lengths):
    """Histogram of training review lengths, with the share each token limit reads in full."""
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    ax.hist(lengths, bins=range(0, 1025, 32), color=LIGHT_BLUE, edgecolor="white", linewidth=1)
    top = ax.get_ylim()[1] * 1.12
    ax.set_ylim(0, top)
    for limit in (128, 256, 512):
        ax.axvline(limit, color=INK, linewidth=1.2)
        share = 100 * np.mean(lengths <= limit)
        ax.annotate(f"{limit} tokens:\n{share:.0f}% fit", (limit, top), (5, -4), color=INK,
                    textcoords="offset points", va="top", fontsize=9)
    ax.set_xlim(0, 1024)
    longer = 100 * np.mean(lengths > 1024)
    style(ax, f"Review length in tokens ({longer:.1f}% are longer than shown)", "Training reviews")
    save(fig, "review_lengths.png")


def accuracy_by_length():
    """Original against final model, from the table that report.py wrote to errors.md."""
    rows = re.findall(
        r"^\| ([^|]*\d) \| ([\d,]+) \| ([\d.]+) \| ([\d.]+) \|$",
        (OUT / "errors.md").read_text(encoding="utf-8"), re.M,
    )
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    x = np.arange(len(rows))
    for offset, column, color, label in ((-0.2, 2, GRAY, "Original (reads 128 tokens)"),
                                         (0.2, 3, BLUE, "Final (reads 512 tokens)")):
        values = [float(row[column]) for row in rows]
        ax.bar(x + offset, values, 0.37, color=color, label=label)
        for position, value in zip(x + offset, values, strict=True):
            ax.text(position, value + 1, f"{value:.1f}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(x, [f"{name}\n({count} reviews)" for name, count, *_ in rows])
    ax.set_ylim(0, 100)
    style(ax, "Review length in tokens", "Test accuracy (%)")
    ax.legend(frameon=False, ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1), labelcolor=INK)
    save(fig, "accuracy_by_length.png")


def training_curves():
    """Training loss and validation accuracy per epoch, averaged over seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=200)
    setups = [("1-original", GRAY, "Original"), ("4-256-tokens", LIGHT_BLUE, "256 tokens"),
              ("5-512-tokens", BLUE, "512 tokens (final)")]
    for name, color, label in setups:
        runs = [json.loads(p.read_text()) for p in sorted((OUT / "runs").glob(f"{name}-seed*"))]
        for ax, key, scale in ((axes[0], "loss", 1), (axes[1], "val", 100)):
            values = scale * np.array([[epoch[key] for epoch in r["history"]] for r in runs])
            epochs = range(1, values.shape[1] + 1)
            ax.fill_between(epochs, values.min(0), values.max(0), color=color, alpha=0.2, lw=0)
            ax.plot(epochs, values.mean(0), color=color, linewidth=2, marker="o", label=label)
    style(axes[0], "Epoch", "Training loss")
    style(axes[1], "Epoch", "Validation accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncols=3, loc="upper center", labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "training_curves.png")
    plt.close(fig)


def confusion_matrix(predicted, actual):
    names = ["negative", "positive"]
    counts = np.array([[np.sum((actual == a) & (predicted == p)) for p in (0, 1)] for a in (0, 1)])
    fig, ax = plt.subplots(figsize=(4.6, 3.8), dpi=200)
    blues = LinearSegmentedColormap.from_list("blues", ["#eaf3fd", BLUE])
    ax.imshow(counts, cmap=blues, vmin=0, vmax=counts.sum() / 2)
    for a in (0, 1):
        for p in (0, 1):
            share = 100 * counts[a, p] / counts[a].sum()
            ax.text(p, a, f"{counts[a, p]:,}\n{share:.1f}%", ha="center", va="center",
                    color="white" if a == p else INK, fontsize=12)
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    style(ax, "Model's verdict", "True label", grid=None)
    save(fig, "confusion_matrix.png")
    print(counts, f"accuracy {np.trace(counts) / counts.sum():.4f}")


def main():
    root = download()
    train, test = load_reviews(root, "train"), load_reviews(root, "test")
    review_lengths(np.array([len(ids) for ids in encode(train["review"], 100_000)]))
    accuracy_by_length()
    training_curves()
    model = load_checkpoint(MODEL)
    probabilities = predict_probabilities(model, encode(test["review"], model.config.max_length))
    confusion_matrix((probabilities > 0.5).astype(int), test["label"].to_numpy())


if __name__ == "__main__":
    main()
