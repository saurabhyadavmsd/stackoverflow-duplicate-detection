"""DupPredictor: multi-factor duplicate question retrieval.

For a new question, every existing question gets four similarity scores:

* title similarity     cosine of TF-IDF vectors of the titles
* body similarity      cosine of TF-IDF vectors of the bodies (code removed)
* tag similarity       Jaccard overlap of the tag sets
* topic similarity     cosine of LDA topic distributions of title + body

The final score is a weighted sum. The weights can be tuned on known
duplicate pairs (``tune_weights``) to maximise recall@k. The design follows
Zhang et al., "Multi-Factor Duplicate Question Detection in Stack Overflow"
(Journal of Computer Science and Technology, 2015).
"""
import itertools
from dataclasses import dataclass, field

import numpy as np
from gensim import corpora, models, similarities

from .preprocess import clean_html, parse_tags, tokenize

FACTORS = ("title", "body", "tags", "topic")


@dataclass
class Question:
    id: str
    title: str
    body: str = ""
    tags: list = field(default_factory=list)


class DupPredictor:
    def __init__(self, num_topics: int = 20, weights: dict | None = None, seed: int = 42):
        self.num_topics = num_topics
        self.seed = seed
        self.weights = weights or {"title": 0.4, "body": 0.2, "tags": 0.2, "topic": 0.2}
        self.questions: list[Question] = []

    # ------------------------------------------------------------------ fitting
    def fit(self, questions: list[Question]) -> "DupPredictor":
        if not questions:
            raise ValueError("need at least one question")
        self.questions = list(questions)
        titles = [tokenize(q.title) for q in self.questions]
        bodies = [tokenize(clean_html(q.body)) for q in self.questions]
        both = [t + b for t, b in zip(titles, bodies)]
        self._tags = [set(parse_tags(q.tags)) for q in self.questions]

        self._title_index = self._build_tfidf(titles)
        self._body_index = self._build_tfidf(bodies)

        self._topic_dict = corpora.Dictionary(both)
        topic_corpus = [self._topic_dict.doc2bow(d) for d in both]
        self._lda = models.LdaModel(
            topic_corpus,
            id2word=self._topic_dict,
            num_topics=self.num_topics,
            passes=15,
            random_state=self.seed,
        )
        self._topic_matrix = np.vstack([self._topic_vector(bow) for bow in topic_corpus])
        return self

    @staticmethod
    def _build_tfidf(docs):
        dictionary = corpora.Dictionary(docs)
        bows = [dictionary.doc2bow(d) for d in docs]
        tfidf = models.TfidfModel(bows)
        index = similarities.SparseMatrixSimilarity(tfidf[bows], num_features=max(len(dictionary), 1))
        return dictionary, tfidf, index

    @staticmethod
    def _query_tfidf(parts, tokens):
        dictionary, tfidf, index = parts
        return np.asarray(index[tfidf[dictionary.doc2bow(tokens)]], dtype=float)

    def _topic_vector(self, bow):
        vec = np.zeros(self.num_topics)
        for topic, p in self._lda.get_document_topics(bow, minimum_probability=0.0):
            vec[topic] = p
        return vec

    # ---------------------------------------------------------------- scoring
    def factor_scores(self, question: Question) -> dict:
        """Return {factor: array of similarities to every indexed question}."""
        title_toks = tokenize(question.title)
        body_toks = tokenize(clean_html(question.body))
        tags = set(parse_tags(question.tags))

        tag_sim = np.array(
            [len(tags & t) / len(tags | t) if (tags or t) else 0.0 for t in self._tags], dtype=float
        )
        qv = self._topic_vector(self._topic_dict.doc2bow(title_toks + body_toks))
        norms = np.linalg.norm(self._topic_matrix, axis=1) * (np.linalg.norm(qv) or 1.0)
        topic_sim = self._topic_matrix @ qv / np.where(norms == 0, 1.0, norms)
        return {
            "title": self._query_tfidf(self._title_index, title_toks),
            "body": self._query_tfidf(self._body_index, body_toks),
            "tags": tag_sim,
            "topic": topic_sim,
        }

    def _combine(self, scores: dict, weights: dict) -> np.ndarray:
        return sum(weights[f] * scores[f] for f in FACTORS)

    def predict(self, question: Question, k: int = 5, exclude_self: bool = True) -> list[dict]:
        """Top-k most likely duplicates of ``question`` among the indexed questions."""
        scores = self.factor_scores(question)
        total = self._combine(scores, self.weights)
        order = np.argsort(-total)
        results = []
        for i in order:
            cand = self.questions[i]
            if exclude_self and cand.id == question.id:
                continue
            results.append(
                {
                    "id": cand.id,
                    "title": cand.title,
                    "score": round(float(total[i]), 4),
                    **{f"{f}_sim": round(float(scores[f][i]), 4) for f in FACTORS},
                }
            )
            if len(results) == k:
                break
        return results

    # ---------------------------------------------------------- evaluation
    def recall_at_k(self, pairs: list[tuple[Question, str]], k: int = 5, weights: dict | None = None) -> float:
        """Share of (new question, id of its original) pairs whose original is in the top k."""
        weights = weights or self.weights
        hits = 0
        for question, original_id in pairs:
            total = self._combine(self.factor_scores(question), weights)
            ranked = [self.questions[i].id for i in np.argsort(-total) if self.questions[i].id != question.id]
            hits += original_id in ranked[:k]
        return hits / len(pairs) if pairs else 0.0

    def tune_weights(self, pairs, k: int = 5, step: float = 0.1) -> dict:
        """Grid-search weights (summing to 1) that maximise recall@k on ``pairs``.

        Ties are broken by mean reciprocal rank, so the chosen weights also
        push the original question as high as possible.
        """
        grid = np.round(np.arange(0, 1 + 1e-9, step), 2)
        cache = [(self.factor_scores(q), q.id, oid) for q, oid in pairs]
        best, best_key = dict(self.weights), (-1.0, -1.0)
        for w in itertools.product(grid, repeat=3):
            last = round(1 - sum(w), 2)
            if last < 0:
                continue
            weights = {f: float(v) for f, v in zip(FACTORS, (*w, last))}
            hits, rr = 0, 0.0
            for scores, qid, oid in cache:
                total = self._combine(scores, weights)
                ranked = [self.questions[i].id for i in np.argsort(-total) if self.questions[i].id != qid]
                rank = ranked.index(oid) + 1 if oid in ranked else None
                hits += rank is not None and rank <= k
                rr += 1 / rank if rank else 0.0
            key = (hits / len(cache), rr / len(cache))
            if key > best_key:
                best, best_key = weights, key
        self.weights = best
        return {"weights": best, f"recall@{k}": round(best_key[0], 3), "mrr": round(best_key[1], 3)}
