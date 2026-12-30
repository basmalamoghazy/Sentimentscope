# SentimentScope

A transformer sentiment classifier built from scratch in PyTorch, and an investigation into why
its first version was beaten by a simple baseline.

The first version, written as a course notebook, reached 77% test accuracy on IMDB movie reviews.
TF-IDF with logistic regression gets 90.5%. I listed four suspected problems, fixed them one at a
time, and measured each fix over three random seeds.

![Test accuracy after each fix](results/ablation.png)

## Try it

The trained model is included, so there is nothing to train or download. You need Python 3.10 or newer.

Run these in the project folder. On Windows (Command Prompt):

```bat
py -m venv .venv
.venv\Scripts\activate
pip install -e ".[app]"
python app.py
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[app]"
python app.py
```

The demo opens at http://127.0.0.1:7860. It rates the whole review, then each sentence on its own.

![The demo rating a mixed review](results/demo.png)

Or from the command line:

```bash
python -m sentimentscope.predict "The acting was superb and I cried at the end."
```

## Results

Accuracy in percent, mean ± standard deviation over seeds. Each "+" row adds to the one above.

| Model | Validation | Test | Seeds |
|---|---|---|---|
| Original model | 78.7 ± 0.6 | 77.8 ± 0.5 | 3 |
| + padding mask | 78.8 ± 0.5 | 77.7 ± 0.1 | 3 |
| + bidirectional attention | 79.6 ± 0.9 | 78.8 ± 0.1 | 3 |
| + 256 tokens (was 128) | 84.4 ± 0.5 | 83.1 ± 0.2 | 3 |
| **+ 512 tokens** | **85.6 ± 0.5** | **85.0 ± 0.1** | 3 |
| TF-IDF + logistic regression | 90.0 | 90.5 | 1 |
| DistilBERT, fine-tuned | 92.1 | 92.9 | 1 |

## What I found

**Cut-off reviews were the main problem.** The original model read 128 tokens, but most reviews are
longer. Reading 512 raised test accuracy by 6.3 points, out of 7.3 gained in total. The original
model got worse as reviews got longer; the final one holds up much better:

| Review length (tokens) | Original | Final |
|---|---|---|
| up to 128 | 83.6 | 86.6 |
| 129-256 | 80.2 | 85.8 |
| 257-512 | 74.0 | 85.2 |
| over 512 | 69.5 | 81.0 |

**Bidirectional attention helped a little** (+1.0 points). The original attention was causal, so each
token saw only the tokens before it. That suits text generation, not classification.

**The padding bug was real but made no measurable difference.** The original model attended to padding
and averaged it like real text. At 128 tokens few reviews need any padding, so there was little to
fix. The mask matters for correctness: without it, a prediction depends on how much padding is added.

**The validation leak was real but its effect was small.** IMDB has many reviews per film. With a random
split, 97% of validation reviews are about films also seen in training. I split by film instead. The
gap between validation and test accuracy went from 1.6 to 0.9 points, which is within the noise of
three seeds.

**The baseline still wins.** The transformer has to learn word meanings from 22,493 reviews, while single
words and word pairs already carry most of the signal here. DistilBERT, which starts from pretrained
language knowledge, does beat the baseline, with 14 times as many parameters (67.0M against 4.8M).

**What still goes wrong.** The final model misses sarcasm: it rates *"Great cast, beautiful sets, and
still two hours I will never get back"* 99.8% positive. Several of its most confident "mistakes" are
glowing reviews labelled negative, which look like sarcasm or wrong labels. See
[results/errors.md](results/errors.md).

**Give it a few sentences.** It was trained on full reviews and is weaker on single short ones. On 20
short sentences I wrote as a quick check, it got 15 right. It missed *"I would not recommend it"* and
*"Boring and far too long"*.

## Design choices

- **Masking happens in two places.** Padding is blocked in attention, by setting its scores to minus
  infinity before the softmax, and it is also left out of the final average. Fixing only one would still
  let padding change the prediction. A test checks that adding padding leaves the output unchanged.
- **Bidirectional attention.** A causal mask stops a model that writes text from seeing the answer. A
  classifier has the whole review in front of it, so the mask only hides useful context.
- **Mean pooling.** Averaging the token vectors gives one vector per review whatever its length, and lets
  every token contribute to the decision.
- **Longer input has a price.** Attention compares every token with every other, so its cost grows with the
  square of the length. Batching reviews of similar length keeps padding, and wasted work, low.
- **Validation split by film.** The test set shares almost no films with training (1 of 3,581), so the
  validation set should not either. Otherwise it measures an easier task than the test does.
- **Three seeds.** Results from a single seed vary by about half a point, more than the padding fix changed
  anything. Without repeats, that noise could pass for an improvement.
- **The test set never chooses anything.** Epochs and the baseline's settings were picked on validation.

## Reproduce the results

```bash
pip install -e ".[pretrained,dev]"
```

| Command | What it does |
|---|---|
| `python -m sentimentscope.predict --test` | Check the included model on the 25,000 test reviews |
| `python -m sentimentscope.baseline` | TF-IDF baseline, under a minute on a CPU |
| `python -m sentimentscope.train --name my-model --max-length 512` | Train one model (GPU recommended) |
| `python -m sentimentscope.ablation` | All 18 runs, about an hour on a GPU; skips runs already in `results/runs` |
| `python -m sentimentscope.distilbert` | Fine-tune DistilBERT (GPU) |
| `python -m sentimentscope.report` | Rebuild the table, chart and error analysis (needs the ablation checkpoints) |
| `pytest` | Tests |

The dataset (80 MB) downloads itself on first use. [notebooks/colab.ipynb](notebooks/colab.ipynb) runs
the experiments on a free Colab GPU.

## Project layout

```
app.py                  browser demo
models/                 the trained model
src/sentimentscope/
    data.py             download, film-level split, tokenizing, batching
    model.py            the transformer
    train.py            training loop
    predict.py          use the trained model
    baseline.py         TF-IDF + logistic regression
    ablation.py         one fix at a time, three seeds each
    distilbert.py       pretrained comparison
    report.py           table, chart, error analysis
results/                saved scores and figures
tests/
```

## Method

- **Model:** 4 pre-norm transformer blocks, 4 heads, 128 dimensions, mean pooling. The code is in
  [model.py](src/sentimentscope/model.py), and attention is written by hand.
- **Data:** 22,493 training and 2,507 validation reviews with no film in common, plus the official
  25,000-review test set.
- **Training:** AdamW, learning rate 3e-4, 6 epochs. The epoch with the best validation accuracy is kept.
- **"Original model"** is the notebook's architecture retrained in this code. HTML line breaks are now
  removed, and the best epoch is kept instead of the last. It scores 77.8%; the notebook scored 77.0%.

**Limits:** the baseline and DistilBERT were run once. 123 test reviews also appear word for word in the
official training set. Fixes were added in one fixed order, so each gain depends on those before it.

## Credits

The project began as a course assignment, and the original architecture followed its starter code. The
restructured code, tests and experiments were developed with AI assistance (Claude Code).
Data: [Maas et al., 2011](https://ai.stanford.edu/~amaas/data/sentiment/). The bundled vocabulary is from
[bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) (Apache 2.0).
