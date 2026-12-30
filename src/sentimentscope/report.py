"""Turn saved runs into results/table.md, results/ablation.png and results/errors.md."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sentimentscope.data import clean, download, encode, load_reviews
from sentimentscope.train import load_checkpoint, predict_probabilities

LABELS = {
    "1-original": "Original notebook model",
    "2-padding-mask": "+ padding mask",
    "3-bidirectional": "+ bidirectional attention",
    "4-256-tokens": "+ 256 tokens (was 128)",
    "5-512-tokens": "+ 512 tokens",
}
INK, MUTED, GRID, BLUE = "#0b0b0b", "#52514e", "#e1e0d9", "#257de0"


def load_runs():
    runs = [json.loads(p.read_text()) for p in Path("results/runs").glob("*.json")]
    return pd.DataFrame(runs)[["name", "seed", "val", "test"]].sort_values(["name", "seed"])


def load_reference(name):
    path = Path(f"results/{name}.json")
    return json.loads(path.read_text()) if path.exists() else None


def table(runs):
    lines = ["| Model | Validation | Test | Seeds |", "|---|---|---|---|"]
    for name, label in (LABELS | {"original-random-split": "Original, random split"}).items():
        rows = 100 * runs[runs["name"] == name][["val", "test"]]
        if len(rows):
            cells = [f"{rows[c].mean():.1f} ± {rows[c].std():.1f}" for c in ("val", "test")]
            lines.append(f"| {label} | {cells[0]} | {cells[1]} | {len(rows)} |")
    references = [("tfidf", "TF-IDF + logistic regression"), ("distilbert", "DistilBERT")]
    for name, label in references:
        if scores := load_reference(name):
            val, test = 100 * scores["val"], 100 * scores["test"]
            lines.append(f"| {label} | {val:.1f} | {test:.1f} | 1 |")
    return "\n".join(lines) + "\n"


def chart(runs, path):
    """Dot plot: one faint dot per seed, one solid dot for the mean."""
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=200)
    for y, name in enumerate(LABELS):
        scores = 100 * runs.loc[runs["name"] == name, "test"]
        ax.scatter(scores, [y] * len(scores), s=30, color=BLUE, alpha=0.35, linewidths=0)
        ax.scatter(scores.mean(), y, s=80, color=BLUE, edgecolors="white", linewidths=1.5, zorder=3)
        ax.annotate(f"{scores.mean():.1f}", (scores.mean(), y), (0, 9), color=INK,
                    textcoords="offset points", ha="center", fontsize=9)
    if baseline := load_reference("tfidf"):
        x = 100 * baseline["test"]
        ax.axvline(x, color=MUTED, linewidth=1.2)
        ax.annotate(f"TF-IDF {x:.1f}", (x, len(LABELS) - 0.7), (-5, 0), color=MUTED,
                    textcoords="offset points", ha="right", va="center", fontsize=9)
    ax.set_yticks(range(len(LABELS)), LABELS.values(), color=INK)
    ax.set_ylim(len(LABELS) - 0.4, -0.7)
    ax.set_xlabel("Test accuracy (%). Small dots are single seeds.", color=MUTED)
    ax.tick_params(length=0, labelcolor=MUTED)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)


def errors(before="1-original", after="5-512-tokens"):
    """Compare accuracy by review length, and list the most confident mistakes."""
    test = load_reviews(download(), "test")
    for column, name in (("before", before), ("after", after)):
        model = load_checkpoint(f"checkpoints/{name}-seed0.pt")
        ids = encode(test["review"], model.config.max_length)
        test[column] = predict_probabilities(model, ids)
    test["tokens"] = [len(ids) for ids in encode(test["review"], 100_000)]
    bins = [0, 128, 256, 512, np.inf]
    names = ["up to 128", "129-256", "257-512", "over 512"]
    test["length"] = pd.cut(test["tokens"], bins, labels=names)
    for column in ("before", "after"):
        test[f"{column}_right"] = (test[column] > 0.5) == test["label"]

    lines = [
        "# Error analysis (test set, seed 0)\n",
        "## Accuracy by review length\n",
        f"| Tokens | Reviews | {LABELS[before]} | Final model |",
        "|---|---|---|---|",
    ]
    for name, group in test.groupby("length", observed=True):
        scores = [100 * group[f"{c}_right"].mean() for c in ("before", "after")]
        lines.append(f"| {name} | {len(group):,} | {scores[0]:.1f} | {scores[1]:.1f} |")
    lines.append("\n## The final model's most confident mistakes\n")
    wrong = test[~test["after_right"]].copy()
    wrong["confidence"] = (wrong["after"] - 0.5).abs()
    for _, row in wrong.nlargest(12, "confidence").iterrows():
        truth = "positive" if row["label"] else "negative"
        text = " ".join(clean(row["review"]).split())
        excerpt = text if len(text) < 500 else f"{text[:250]} [...] {text[-250:]}"
        lines.append(f"- **Labelled {truth}**, P(positive) = {row['after']:.3f}: {excerpt}")
    return "\n".join(lines) + "\n"


def main():
    runs = load_runs()
    Path("results/table.md").write_text(table(runs))
    print(table(runs))
    chart(runs, "results/ablation.png")
    Path("results/errors.md").write_text(errors())


if __name__ == "__main__":
    main()
