"""Train one configuration and report validation and test accuracy.

Example: python -m sentimentscope.train --name full --max-length 256
"""

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sentimentscope.data import batches, download, encode, load_reviews, split_train_val
from sentimentscope.model import ModelConfig, SentimentTransformer


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pad_length(config):
    """Without a padding mask, padding changes the output, so its amount must stay fixed."""
    return None if config.mask_padding else config.max_length


@torch.no_grad()
def predict_probabilities(model, sequences, batch_size=64):
    """Return P(positive) for each sequence, in the original order."""
    model.eval()
    device = next(model.parameters()).device
    probabilities = np.zeros(len(sequences))
    dummy = np.zeros(len(sequences), dtype=int)
    for ids, _, positions in batches(sequences, dummy, batch_size, pad_length(model.config)):
        probabilities[positions] = model(ids.to(device)).softmax(-1)[:, 1].cpu().numpy()
    return probabilities


def accuracy(model, sequences, labels):
    return float(((predict_probabilities(model, sequences) > 0.5) == np.asarray(labels)).mean())


def fit(config, train, val, epochs=6, lr=3e-4, batch_size=32, seed=0):
    """Train and return the model from the epoch with the best validation accuracy.

    `train` and `val` are (sequences, labels) pairs.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = pick_device()
    model = SentimentTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    history, best_state, best_val = [], None, -1.0
    for epoch in range(1, epochs + 1):
        start, total_loss = time.time(), 0.0
        model.train()
        for ids, labels, _ in batches(*train, batch_size, pad_length(config), rng):
            loss = loss_fn(model(ids.to(device)), labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        val_accuracy = accuracy(model, *val)
        history.append({"epoch": epoch, "loss": total_loss / len(train[0]), "val": val_accuracy})
        print(
            f"epoch {epoch}: loss {history[-1]['loss']:.3f}  val {val_accuracy:.4f}  "
            f"({time.time() - start:.0f}s)",
            flush=True,
        )
        if val_accuracy > best_val:
            best_val, best_state = val_accuracy, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, history


def run(name, config, by_film=True, epochs=6, seed=0, data_dir="data", out_dir="results/runs"):
    """Train on IMDB, then save metrics (tracked in git) and the checkpoint (not tracked)."""
    root = download(data_dir)
    train, val = split_train_val(load_reviews(root, "train"), by_film)
    test = load_reviews(root, "test")
    encoded = [(encode(f["review"], config.max_length), f["label"]) for f in (train, val, test)]

    model, history = fit(config, *encoded[:2], epochs=epochs, seed=seed)
    result = {
        "name": name,
        "seed": seed,
        "split": "film" if by_film else "random",
        "config": asdict(config),
        "history": history,
        "val": max(h["val"] for h in history),
        "test": accuracy(model, *encoded[2]),
    }
    print(f"{name} seed {seed}: val {result['val']:.4f}  test {result['test']:.4f}", flush=True)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)
    (Path(out_dir) / f"{name}-seed{seed}.json").write_text(json.dumps(result, indent=1))
    state = {"config": asdict(config), "state": model.state_dict()}
    torch.save(state, f"checkpoints/{name}-seed{seed}.pt")
    return result


def load_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = SentimentTransformer(ModelConfig(**saved["config"]))
    model.load_state_dict(saved["state"])
    return model.to(pick_device()).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--no-padding-mask", action="store_true")
    parser.add_argument("--random-split", action="store_true")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = ModelConfig(
        max_length=args.max_length,
        dropout=args.dropout,
        causal=args.causal,
        mask_padding=not args.no_padding_mask,
    )
    run(args.name, config, not args.random_split, args.epochs, args.seed)


if __name__ == "__main__":
    main()
