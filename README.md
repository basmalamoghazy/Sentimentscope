# SentimentScope

**A transformer built from scratch in PyTorch that classifies movie reviews, and a study of what was
holding it back.**

My first version reached 77% test accuracy on IMDB, while a simple word-counting model gets 90.5%. I listed
four suspected problems, fixed them one at a time, and measured each fix over three random seeds. Test
accuracy rose from **77.8% to 85.0%**, and nearly all of the gain came from one fix.

![Test accuracy after each fix](results/ablation.png)

## Results

| Model | Test accuracy |
|---|---|
| Original model | 77.8 ± 0.5 |
| + padding mask | 77.7 ± 0.1 |
| + bidirectional attention | 78.8 ± 0.1 |
| + 256 tokens (was 128) | 83.1 ± 0.2 |
| **+ 512 tokens (final model)** | **85.0 ± 0.1** |
| TF-IDF + logistic regression | 90.5 |
| DistilBERT, fine-tuned | 92.9 |

Percent on the 25,000 official test reviews. Each "+" row adds to the one above. The transformer rows are
mean ± standard deviation over three seeds; the last two rows are single runs. Validation scores are in
[results/table.md](results/table.md).

## Try it

The trained model is included. You need Python 3.10 or newer, and no GPU.

Windows (Command Prompt), in the project folder:

```bat
py -m venv .venv
.venv\Scripts\activate
pip install -e ".[app]"
python app.py
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[app]"
python app.py
```

The demo opens at http://127.0.0.1:7860. It rates the whole review, then each sentence on its own.

![The demo rating a mixed review](results/demo.png)

There is a command line version too:

```bash
python -m sentimentscope.predict "The acting was superb and I cried at the end."
```

## What I found

**Cut-off reviews were the main problem.** The original model read only 128 tokens, and 87% of test reviews
are longer. Reading 512 gave 6.3 of the 7.3 points gained, and helped long reviews most:

| Review length (tokens) | Original | Final |
|---|---|---|
| up to 128 | 83.6 | 86.6 |
| 129-256 | 80.2 | 85.8 |
| 257-512 | 74.0 | 85.2 |
| over 512 | 69.5 | 81.0 |

**Bidirectional attention helped a little (+1.0 point).** The original attention was causal: each token saw
only the ones before it. Generating text needs that, but a classifier has the whole review in front of it.

**The padding bug was real, but fixing it changed nothing measurable.** The original model treated padding as
words. At 128 tokens few reviews are padded, so little was lost. The fix still matters: without it, a
prediction depends on how much padding is added.

**The validation set was leaking, with a small effect.** IMDB has many reviews per film, and with a random
split 97% of validation reviews were about films also in training. Splitting by film narrowed the gap between
validation and test accuracy from 1.6 to 0.9 points, which is within the noise of three seeds.

**The simple baseline still wins.** My likely explanation: single words carry most of the signal, and TF-IDF
uses them directly, while the transformer must learn what every word means from 22,493 reviews. DistilBERT
starts with that knowledge and beats both, with 14 times the parameters (67.0M against 4.8M).

## Where it fails

- **Sarcasm.** It rates *"Great cast, beautiful sets, and still two hours I will never get back"* 99.8%
  positive.
- **Very short text.** It was trained on full reviews. In a quick check on 20 short sentences it got 15 right,
  and missed *"I would not recommend it"*.
- **Questionable labels.** Several of its most confident errors are glowing reviews labelled negative. See the
  [error analysis](results/errors.md).

## How it works

A review is split into word pieces, and each becomes a 128-number vector with its position added. Four
transformer blocks with four attention heads each let the tokens exchange information. The token vectors are
then averaged, and a linear layer turns the average into a verdict. Attention is written by hand in
[model.py](src/sentimentscope/model.py).

The choices that mattered:

- **Padding is masked twice:** in attention, and in the final average. Fixing only one would still let padding
  change the prediction. A test checks that it doesn't.
- **Reviews of similar length are batched together.** The cost of attention grows with the square of the
  length, so this avoids a lot of wasted work.
- **Validation is split by film,** because the test set shares almost no films with training (1 of 3,581).
- **Every setup is trained three times.** Seeds alone move the score by about half a point, enough to pass for
  an improvement.
- **The test set is never used to choose anything.** Epochs and baseline settings are picked on validation.

Training uses AdamW with a learning rate of 3e-4 for 6 epochs, and keeps the epoch with the best validation
accuracy.

## Reproduce it

```bash
pip install -e ".[pretrained,dev]"
```

| Command | What it does |
|---|---|
| `pytest` | Run the tests |
| `python -m sentimentscope.predict --test` | Score the included model on the test set |
| `python -m sentimentscope.baseline` | Train the TF-IDF baseline, under a minute on a CPU |
| `python -m sentimentscope.train --name my-model --max-length 512` | Train one model (GPU recommended) |
| `python -m sentimentscope.ablation` | Run the ablation, about an hour on a GPU; skips runs in `results/runs` |
| `python -m sentimentscope.distilbert` | Fine-tune DistilBERT (GPU) |
| `python -m sentimentscope.report` | Rebuild the table, chart and error analysis from the ablation |

The dataset (80 MB) downloads itself on first use. No GPU? [This notebook](notebooks/colab.ipynb) runs the
experiments on Google Colab.

## Limits

- "Original model" is the first version's architecture retrained in this code, with HTML line breaks removed
  and the best epoch kept. It scores 77.8%; the first version itself scored 77.0%.
- Fixes were added in one fixed order, so each gain depends on those before it.
- 123 test reviews also appear word for word in the official training set.

## Credits

This began as a course assignment, and the original architecture followed its starter code. The restructured
code, tests and experiments were developed with AI assistance (Claude Code). Data:
[Maas et al., 2011](https://ai.stanford.edu/~amaas/data/sentiment/). The bundled vocabulary is from
[bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) (Apache 2.0).
