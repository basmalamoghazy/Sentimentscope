"""Download IMDB, split it, and turn reviews into batches of token ids."""

import re
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tokenizers import BertWordPieceTokenizer

URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
VOCAB = Path(__file__).parent / "assets" / "bert-base-uncased-vocab.txt"
PAD_ID = 0


def download(data_dir="data"):
    """Download and unpack the official dataset once; return its folder."""
    root = Path(data_dir) / "aclImdb"
    if not (root / "test" / "urls_neg.txt").exists():
        Path(data_dir).mkdir(parents=True, exist_ok=True)
        archive = Path(data_dir) / "aclImdb_v1.tar.gz"
        if not archive.exists():
            print("Downloading IMDB (80 MB)...")
            partial = archive.with_suffix(".part")
            urllib.request.urlretrieve(URL, partial)
            partial.rename(archive)
        with tarfile.open(archive) as tar:
            tar.extractall(data_dir, filter="data")
    return root


def load_reviews(root, part):
    """Load `part` ("train" or "test") as a frame with review, label and film columns.

    File `<i>_<stars>.txt` matches line i of `urls_<label>.txt`, which links to the film.
    """
    rows = []
    for label, name in enumerate(["neg", "pos"]):
        urls = (Path(root) / part / f"urls_{name}.txt").read_text().splitlines()
        for path in (Path(root) / part / name).glob("*.txt"):
            index = int(path.stem.split("_")[0])
            film = re.search(r"tt\d+", urls[index]).group()
            rows.append((index, path.read_text(encoding="utf-8"), label, film))
    frame = pd.DataFrame(rows, columns=["index", "review", "label", "film"])
    return frame.sort_values(["label", "index"]).drop(columns="index").reset_index(drop=True)


def split_train_val(frame, by_film=True, val_fraction=0.1, seed=42):
    """Split into train and validation. With `by_film`, no film appears on both sides."""
    rng = np.random.default_rng(seed)
    if by_film:
        films = rng.permutation(np.sort(frame["film"].unique()))
        cumulative = frame["film"].value_counts().loc[films].cumsum().to_numpy()
        n_films = np.searchsorted(cumulative, val_fraction * len(frame)) + 1
        in_val = frame["film"].isin(films[:n_films]).to_numpy()
    else:
        in_val = np.zeros(len(frame), dtype=bool)
        in_val[rng.permutation(len(frame))[: int(val_fraction * len(frame))]] = True
    return frame[~in_val].reset_index(drop=True), frame[in_val].reset_index(drop=True)


def clean(text):
    """Replace the HTML line breaks that IMDB reviews contain with spaces."""
    return re.sub(r"<br\s*/?>", " ", text)


def encode(texts, max_length):
    """Tokenize to lists of ids, truncated to `max_length` including [CLS] and [SEP]."""
    tokenizer = BertWordPieceTokenizer(str(VOCAB), lowercase=True)
    tokenizer.enable_truncation(max_length)
    return [e.ids for e in tokenizer.encode_batch([clean(t) for t in texts])]


def pad(sequences, length=None):
    """Right-pad id lists to `length`, or to the longest sequence."""
    length = length or max(map(len, sequences))
    batch = torch.full((len(sequences), length), PAD_ID)
    for row, ids in enumerate(sequences):
        batch[row, : len(ids)] = torch.tensor(ids)
    return batch


def batches(sequences, labels, batch_size, pad_to=None, rng=None):
    """Yield (ids, labels, positions) with reviews of similar length batched together.

    Grouping by length means less padding, so less wasted compute. Pass `rng` to shuffle:
    reviews are then only sorted inside random pools of 50 batches, and batch order is random.
    """
    lengths = np.array([len(s) for s in sequences])
    if rng is None:
        order = np.argsort(lengths, kind="stable")
    else:
        order = rng.permutation(len(sequences))
        pool = 50 * batch_size
        order = np.concatenate(
            [p[np.argsort(lengths[p])] for p in np.split(order, range(pool, len(order), pool))]
        )
    groups = np.split(order, range(batch_size, len(order), batch_size))
    if rng is not None:
        rng.shuffle(groups)
    labels = np.asarray(labels)
    for group in groups:
        yield pad([sequences[i] for i in group], pad_to), torch.tensor(labels[group]), group
