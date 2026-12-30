"""Use the trained model from the command line.

python -m sentimentscope.predict "A lovely film."   classify a review
python -m sentimentscope.predict --test             measure accuracy on the 25,000 test reviews
"""

import argparse
import re
from pathlib import Path

from sentimentscope.data import clean, download, encode, load_reviews
from sentimentscope.train import accuracy, load_checkpoint, predict_probabilities

MODEL = Path(__file__).parents[2] / "models" / "sentimentscope.pt"


def score(model, texts):
    """Return P(positive) for each text."""
    return predict_probabilities(model, encode(texts, model.config.max_length))


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", " ".join(clean(text).split()))
    return [p for p in parts if re.search(r"\w", p)]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("review", nargs="?")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    if not args.review and not args.test:
        parser.error("give a review in quotes, or --test")

    model = load_checkpoint(args.model)
    if args.review:
        positive = score(model, [args.review])[0]
        name = "positive" if positive > 0.5 else "negative"
        print(f"{name} ({max(positive, 1 - positive):.1%} confidence)")
    if args.test:
        test = load_reviews(download(), "test")
        print("Scoring 25,000 reviews; this takes several minutes on a CPU...", flush=True)
        sequences = encode(test["review"], model.config.max_length)
        print(f"test accuracy: {accuracy(model, sequences, test['label']):.2%}")


if __name__ == "__main__":
    main()
