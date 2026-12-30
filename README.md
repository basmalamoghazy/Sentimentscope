# SentimentScope

**A transformer built from scratch in PyTorch that classifies movie reviews, and a study of what was
holding it back.**

My first version reached 77% test accuracy on IMDB, while a simple word-counting model gets 90.5%. I listed
four suspected problems, fixed them one at a time, and measured each fix over three random seeds. Test
accuracy rose from **77.8% to 85.0%**, and nearly all of the gain came from one fix.

![Test accuracy after each fix](results/ablation.png)

## About the project

**The task.** Read a movie review and decide whether it is positive or negative. The data is the IMDB
dataset: 50,000 labelled reviews, half for training and half for testing, evenly split between the two
classes.

**The goal.** Not only a working classifier, but an explanation of its score. A neural network that loses to
counting words has something to teach, so I treated the first version as a case to investigate.

**What is in this repository**

- A transformer written from scratch, including attention
- A TF-IDF baseline and a fine-tuned DistilBERT to compare it with
- An ablation study: 6 setups, 3 seeds each, 18 training runs
- The trained model, a browser demo and a command line tool
- Automated tests, and a notebook to rerun everything on a free GPU

### What was done, step by step

1. **Built a first version.** A small transformer in a notebook, trained from scratch. It reached 77%.
2. **Checked it against something simple.** TF-IDF with logistic regression reached 90.5% in under a minute,
   so something was limiting the transformer.
3. **Listed four suspects.** Padding treated as real words, attention that only looks backwards, reviews cut
   off at 128 tokens, and a validation set sharing films with training.
4. **Made validation fair.** Rebuilt the split so that no film appears on both sides.
5. **Tested one fix at a time.** Trained every setup with three seeds, to tell real gains from luck.
6. **Compared with a pretrained model.** Fine-tuned DistilBERT on the same split: 92.9%.
7. **Studied the errors.** Looked at accuracy by review length, the balance between classes, and the most
   confident mistakes.
8. **Made it usable.** Packaged the final model with a demo, a command line tool and tests.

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

### Cut-off reviews were the main problem

The original model read only the first 128 tokens, and only 12% of training reviews are that short:

![Distribution of review lengths with the three token limits](results/review_lengths.png)

Reading 512 tokens gave 6.3 of the 7.3 points gained. The original model got steadily worse as reviews got
longer. The final one stays close to level until reviews pass its own limit:

![Accuracy by review length, original against final](results/accuracy_by_length.png)

### The other three suspects mattered less

**Bidirectional attention helped a little (+1.0 point).** The original attention was causal: each token saw
only the ones before it. Generating text needs that, but a classifier has the whole review in front of it.

**The padding bug was real, but fixing it changed nothing measurable.** The original model treated padding as
words. At 128 tokens few reviews are padded, so little was lost. The fix still matters: without it, a
prediction depends on how much padding is added.

**The validation set was leaking, with a small effect.** IMDB has many reviews per film, and with a random
split 97% of validation reviews were about films also in training. Splitting by film narrowed the gap between
validation and test accuracy from 1.6 to 0.9 points, which is within the noise of three seeds.

### The simple baseline still wins

My likely explanation: single words carry most of the signal, and TF-IDF
uses them directly, while the transformer must learn what every word means from 22,493 reviews. DistilBERT
starts with that knowledge and beats both, with 14 times the parameters (67.0M against 4.8M).

### More epochs would not help

![Training loss and validation accuracy per epoch](results/training_curves.png)

Training loss keeps falling, but validation accuracy levels off after epoch 4 or 5: from there the model is
memorizing training reviews rather than learning anything general. Lines are means over three seeds, and
shaded bands show the lowest and highest seed.

## Where it fails

<img src="results/confusion_matrix.png" width="420" alt="Confusion matrix on the test set">

- **Positive reviews.** It misses 18% of positive reviews but only 12% of negative ones, so it leans negative.

- **Sarcasm.** It rates *"Great cast, beautiful sets, and still two hours I will never get back"* 99.8%
  positive.
- **Very short text.** It was trained on full reviews. In a quick check on 20 short sentences it got 15 right,
  and missed *"I would not recommend it"*.
- **Questionable labels.** Several of its most confident errors are glowing reviews labelled negative. See the
  [error analysis](results/errors.md).

## How it works

```mermaid
flowchart TD
    A["Review text"] --> B["Split into word pieces<br/>up to 512 tokens"]
    B --> C["Token embedding + position embedding<br/>128 numbers per token"]
    C --> D["Transformer block x 4<br/>4-head attention, then feed-forward"]
    D --> E["Average over real tokens<br/>padding left out"]
    E --> F["Linear layer"]
    F --> G["Positive or negative"]
```

In each block, attention lets every token gather information from the others, and the feed-forward layer then
processes each token by itself. Averaging turns any number of tokens into one vector for the classifier. The
model has 4.8M parameters, most of them in the token embeddings. Attention is written by hand in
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
| `python -m sentimentscope.report` | Rebuild the table, ablation chart and error analysis after an ablation |
| `python -m sentimentscope.figures` | Redraw the other figures, a few minutes on a CPU |

The dataset (80 MB) downloads itself on first use. No GPU? [This notebook](notebooks/colab.ipynb) runs the
experiments on Google Colab.

### Project layout

```
app.py                  browser demo
models/                 the trained model
notebooks/              rerun the experiments on Colab
results/                scores, figures and error analysis
src/sentimentscope/
    data.py             download, split by film, tokenize, batch
    model.py            the transformer
    train.py            training loop
    predict.py          use the trained model
    baseline.py         TF-IDF + logistic regression
    ablation.py         one fix at a time, three seeds each
    distilbert.py       pretrained comparison
    report.py           results table and error analysis
    figures.py          the other figures
tests/                  automated tests
```

## Limits

- "Original model" is the first version's architecture retrained in this code, with HTML line breaks removed
  and the best epoch kept. It scores 77.8%; the first version itself scored 77.0%.
- Fixes were added in one fixed order, so each gain depends on those before it.
- 123 test reviews also appear word for word in the official training set.

