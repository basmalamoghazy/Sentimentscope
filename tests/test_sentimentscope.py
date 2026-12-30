import numpy as np
import pandas as pd
import pytest
import torch

from sentimentscope.data import batches, clean, encode, pad, split_train_val
from sentimentscope.model import ModelConfig, SentimentTransformer
from sentimentscope.predict import MODEL, score, split_sentences
from sentimentscope.train import fit, load_checkpoint, predict_probabilities


def tiny(**overrides):
    torch.manual_seed(0)
    settings = {"d_embed": 16, "num_layers": 2, "num_heads": 2, "max_length": 32} | overrides
    return SentimentTransformer(ModelConfig(**settings)).eval()


def test_padding_does_not_change_the_output():
    model, ids = tiny(), [[101, 2307, 3185, 102]]
    torch.testing.assert_close(model(pad(ids)), model(pad(ids, 32)))


def test_without_the_mask_padding_does_change_the_output():
    """The bug in the original notebook, kept behind a flag for the ablation."""
    model, ids = tiny(mask_padding=False), [[101, 2307, 3185, 102]]
    assert not torch.allclose(model(pad(ids)), model(pad(ids, 32)))


@pytest.mark.parametrize("causal", [True, False])
def test_only_a_causal_model_ignores_later_tokens(causal):
    model = tiny(causal=causal)
    seen = []
    model.norm.register_forward_hook(lambda _m, _i, output: seen.append(output))
    model(torch.tensor([[101, 2307, 3185]]))
    model(torch.tensor([[101, 2307, 9999]]))
    first_token_unchanged = torch.allclose(seen[0][:, 0], seen[1][:, 0])
    assert first_token_unchanged == causal


def test_film_split_keeps_each_film_on_one_side():
    frame = pd.DataFrame({"film": np.repeat([f"tt{i}" for i in range(100)], 10), "label": 0})
    train, val = split_train_val(frame, by_film=True)
    assert not set(train["film"]) & set(val["film"])
    assert len(val) == 100 and len(train) == 900
    train, val = split_train_val(frame, by_film=False)
    assert set(train["film"]) & set(val["film"])


def test_encode_cleans_and_truncates():
    assert clean("Good.<br /><br />Bad.") == "Good.  Bad."
    short, long = encode(["Great movie", "word " * 100], max_length=16)
    assert short == [101, 2307, 3185, 102]
    assert len(long) == 16 and long[-1] == 102


def test_batches_cover_every_review_once_with_matching_labels():
    sequences = [[i + 1] * (i % 7 + 1) for i in range(101)]
    seen = []
    for ids, labels, _ in batches(sequences, range(101), 8, rng=np.random.default_rng(0)):
        assert (ids[:, 0] == labels + 1).all()
        seen += labels.tolist()
    assert sorted(seen) == list(range(101))


def test_model_learns_and_predictions_keep_input_order():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 200)
    sequences = [
        [101, *rng.integers(1000, 1050, rng.integers(1, 20)), 2000 + y, 102] for y in labels
    ]
    config = ModelConfig(d_embed=16, num_layers=1, num_heads=2, max_length=32)
    model, history = fit(config, (sequences, labels), (sequences, labels), epochs=8, lr=5e-3)
    assert history[-1]["loss"] < history[0]["loss"]
    assert ((predict_probabilities(model, sequences) > 0.5) == labels).mean() > 0.95


def test_shipped_model_handles_clear_reviews():
    model = load_checkpoint(MODEL)
    good, bad = score(model, ["A wonderful, moving film. I loved it.", "Awful. A waste of time."])
    assert good > 0.9 and bad < 0.1


def test_split_sentences():
    assert split_sentences("Good.<br /><br />Bad! ... Why?") == ["Good.", "Bad!", "Why?"]
    assert split_sentences("  ") == []
