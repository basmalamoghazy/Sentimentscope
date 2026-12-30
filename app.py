"""Try the model in your browser: python app.py"""

import gradio as gr

from sentimentscope.predict import MODEL, score, split_sentences
from sentimentscope.train import load_checkpoint

EXAMPLES = [
    "I went in expecting very little and left completely won over. The two leads are wonderful "
    "together, the script is sharp and funny, and the ending had the whole room in tears.",
    "What a waste of a good idea. The plot makes no sense, the dialogue is painfully bad, and "
    "nobody on screen seems to care. Avoid it.",
    "The photography is gorgeous and the music is lovely. Sadly the story goes nowhere, and the "
    "second half drags badly. I wanted to love it, but I was mostly bored.",
    "Great cast, beautiful sets, and still two hours I will never get back.",
]

model = load_checkpoint(MODEL)


def classify(review):
    """Return the overall verdict, then each sentence with its own verdict."""
    sentences = split_sentences(review)
    if not sentences:
        return None, None
    positive, *each = score(model, [review, *sentences]).tolist()
    overall = {"positive": positive, "negative": 1 - positive}
    # The trailing space keeps neighbouring sentences apart on screen.
    parts = [
        (text + " ", "positive" if p > 0.5 else "negative")
        for text, p in zip(sentences, each, strict=True)
    ]
    return overall, parts


with gr.Blocks(title="SentimentScope") as demo:
    gr.Markdown(
        "# SentimentScope\n"
        "Write a movie review and a transformer built from scratch decides whether you liked it. "
        "It is right on about 85% of the IMDB test reviews. It was trained on full reviews, so "
        "give it a few sentences: very short ones are less reliable."
    )
    with gr.Row():
        with gr.Column():
            review = gr.Textbox(lines=8, label="Movie review", placeholder="I thought it was...")
            with gr.Row():
                clear = gr.Button("Clear")
                submit = gr.Button("Analyze", variant="primary")
        with gr.Column():
            verdict = gr.Label(label="Whole review")
            sentences = gr.HighlightedText(
                label="Each sentence on its own",
                color_map={"positive": "green", "negative": "red"},
                show_legend=True,
            )
    gr.Examples(EXAMPLES, review, label="Examples (the last one is sarcastic, and fools the model)")
    submit.click(classify, review, [verdict, sentences])
    clear.click(lambda: ("", None, None), None, [review, verdict, sentences])

if __name__ == "__main__":
    demo.launch(inbrowser=True)
