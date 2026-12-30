"""TF-IDF + logistic regression: the simple baseline every deep model should have to beat."""

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from sentimentscope.data import clean, download, load_reviews, split_train_val


def build(C=1.0):
    return make_pipeline(
        TfidfVectorizer(preprocessor=lambda t: clean(t).lower(), ngram_range=(1, 2), min_df=3,
                        sublinear_tf=True),
        LogisticRegression(C=C, max_iter=1000),
    )


def main():
    root = download()
    train, val = split_train_val(load_reviews(root, "train"))
    test = load_reviews(root, "test")
    scores = {}
    for C in (1.0, 10.0):
        model = build(C).fit(train["review"], train["label"])
        scores[C] = (model.score(val["review"], val["label"]), model)
        print(f"C={C}: val {scores[C][0]:.4f}")
    C = max(scores, key=lambda c: scores[c][0])
    result = {
        "name": "tfidf",
        "C": C,
        "val": scores[C][0],
        "test": scores[C][1].score(test["review"], test["label"]),
    }
    print(f"tfidf: val {result['val']:.4f}  test {result['test']:.4f}")
    Path("results").mkdir(exist_ok=True)
    Path("results/tfidf.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
