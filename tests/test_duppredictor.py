from pathlib import Path

import pytest

from duppredictor import DupPredictor, Question
from duppredictor.data import load_csv
from duppredictor.preprocess import clean_html, parse_tags, tokenize

DATA = Path(__file__).resolve().parent.parent / "data" / "sample_questions.csv"


@pytest.fixture(scope="module")
def fitted():
    questions, dup_pairs = load_csv(DATA)
    model = DupPredictor(num_topics=12).fit(questions)
    by_id = {q.id: q for q in questions}
    pairs = [(by_id[d], o) for d, o in dup_pairs]
    return model, pairs


def test_preprocessing():
    assert parse_tags("<python><list>") == ["list", "python"]
    assert parse_tags("python|pandas") == ["pandas", "python"]
    assert "print" not in clean_html("<p>hi</p><pre><code>print(1)</code></pre>")
    toks = tokenize("How do I reverse the lists in C++?")
    assert "c++" in toks and "the" not in toks and "revers" in toks


def test_predict_returns_k_ranked_results(fitted):
    model, _ = fitted
    res = model.predict(Question("q", "Reverse a Python list", "", ["python", "list"]), k=3)
    assert len(res) == 3
    assert res[0]["id"] in {"1", "21"}
    assert res[0]["score"] >= res[1]["score"] >= res[2]["score"]
    assert set(res[0]) >= {"title_sim", "body_sim", "tags_sim", "topic_sim"}


def test_recall_on_sample_is_high(fitted):
    model, pairs = fitted
    assert len(pairs) == 12
    assert model.recall_at_k(pairs, k=5) >= 0.8


def test_tuning_does_not_lower_recall(fitted):
    model, pairs = fitted
    before = model.recall_at_k(pairs, k=1)
    result = model.tune_weights(pairs, k=1)
    assert abs(sum(result["weights"].values()) - 1) < 1e-6
    assert model.recall_at_k(pairs, k=1) >= before
