"""Fine-tune pretrained DistilBERT on the same split, for comparison. Needs a GPU.

Example: python -m sentimentscope.distilbert
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification

from sentimentscope.data import PAD_ID, batches, download, encode, load_reviews, split_train_val
from sentimentscope.train import accuracy, pick_device


class DistilBert(nn.Module):
    """Give DistilBERT the same interface as SentimentTransformer: ids in, logits out."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.config = argparse.Namespace(mask_padding=True)

    def forward(self, ids):
        return self.model(input_ids=ids, attention_mask=(ids != PAD_ID).long()).logits


def fine_tune(model, train, val, epochs=2, lr=2e-5, batch_size=16, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = pick_device()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * -(-len(train[0]) // batch_size)
    schedule = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.0, total_iters=steps)
    best_val, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for ids, labels, _ in batches(*train, batch_size, rng=rng):
            loss = nn.functional.cross_entropy(model(ids.to(device)), labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
        val_accuracy = accuracy(model, *val)
        print(f"epoch {epoch}: val {val_accuracy:.4f}", flush=True)
        if val_accuracy > best_val:
            best_val, best_state = val_accuracy, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best_val


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = download()
    train, val = split_train_val(load_reviews(root, "train"))
    test = load_reviews(root, "test")
    encoded = [(encode(f["review"], args.max_length), f["label"]) for f in (train, val, test)]
    torch.manual_seed(args.seed)  # the new classification head is initialised randomly
    pretrained = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased")
    model, val_accuracy = fine_tune(
        DistilBert(pretrained), *encoded[:2], epochs=args.epochs, seed=args.seed
    )
    result = {"name": "distilbert", "val": val_accuracy, "test": accuracy(model, *encoded[2])}
    print(f"distilbert: val {result['val']:.4f}  test {result['test']:.4f}")
    Path("results").mkdir(exist_ok=True)
    Path("results/distilbert.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
