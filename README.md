# Stack Overflow Duplicate Question Detection (DupPredictor)

A Python implementation of **DupPredictor**, which retrieves the top-k most likely duplicates of a new Stack Overflow question using **title, body, tag and latent-topic similarity**. Built with **Gensim** (TF-IDF and LDA) and **NLTK** (stop words and stemming).

The approach follows Zhang et al., *Multi-Factor Duplicate Question Detection in Stack Overflow*, Journal of Computer Science and Technology, 2015.

![Demo: top-3 duplicate candidates with their factor scores](docs/demo.png)


## How it works

For a new question, every indexed question gets four scores:

| Factor | How it is computed |
|---|---|
| Title similarity | Cosine similarity of TF-IDF vectors of the titles |
| Body similarity | Cosine similarity of TF-IDF vectors of the bodies (HTML and code blocks removed) |
| Tag similarity | Jaccard overlap of the two tag sets |
| Topic similarity | Cosine similarity of LDA topic distributions of title + body |

The final score is a weighted sum of the four. `tune_weights` grid-searches the weights on known duplicate pairs to maximise recall@k, breaking ties by mean reciprocal rank.

Text preprocessing (NLTK): lower-casing, a tokenizer that keeps programming terms such as `c++`, `c#` and `node.js`, stop-word removal and Porter stemming.

## Project structure

```
duppredictor/
  preprocess.py   HTML cleaning, tokenizing, stop words, stemming, tag parsing
  model.py        DupPredictor: factor scores, ranking, recall@k, weight tuning
  data.py         Load a CSV, or a Stack Exchange dump (Posts.xml + PostLinks.xml)
  __main__.py     Command line interface
data/sample_questions.csv   34 example questions, 12 marked as duplicates
tests/                      pytest suite
```

## Quick start

```bash
pip install -r requirements.txt
python -m nltk.downloader stopwords   # optional; a built-in list is used otherwise

# find duplicates of a new question
python -m duppredictor search "how to flip a python list backwards" --tags python -k 3

# recall@k on the labelled duplicates, then tune the weights
python -m duppredictor evaluate -k 5 --tune
```

Use it from Python:

```python
from duppredictor import DupPredictor, Question
from duppredictor.data import load_csv

questions, _ = load_csv("data/sample_questions.csv")
model = DupPredictor(num_topics=12).fit(questions)
model.predict(Question("new", "Reverse a list in Python", "", ["python"]), k=5)
```

Each result includes the combined `score` and the four factor scores (`title_sim`, `body_sim`, `tags_sim`, `topic_sim`).

## Using real Stack Overflow data

Download a Stack Exchange data dump from the [Internet Archive](https://archive.org/details/stackexchange) and load it:

```python
from duppredictor.data import load_posts_xml, load_post_links
questions = load_posts_xml("Posts.xml", limit=100_000)
duplicate_pairs = load_post_links("PostLinks.xml")  # LinkTypeId=3 = duplicate
```

The bundled sample is small, so the weights it tunes to (and its near-perfect recall) say little. Tune on a real dump before relying on the weights.

## Tests

```bash
pytest -q
```
