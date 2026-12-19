"""Command line interface.

    python -m duppredictor search "How do I reverse a list in Python?" --tags python,list -k 5
    python -m duppredictor evaluate -k 5 --tune
"""
import argparse
import json
from pathlib import Path

from .data import load_csv
from .model import DupPredictor, Question

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "sample_questions.csv"


def main():
    parser = argparse.ArgumentParser(prog="duppredictor")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="CSV of questions")
    parser.add_argument("--topics", type=int, default=12)
    sub = parser.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search", help="find likely duplicates of a new question")
    s.add_argument("title")
    s.add_argument("--body", default="")
    s.add_argument("--tags", default="")
    s.add_argument("-k", type=int, default=5)

    e = sub.add_parser("evaluate", help="recall@k on the labelled duplicates in the CSV")
    e.add_argument("-k", type=int, default=5)
    e.add_argument("--tune", action="store_true", help="grid-search the factor weights first")

    args = parser.parse_args()
    questions, dup_pairs = load_csv(args.data)
    model = DupPredictor(num_topics=args.topics).fit(questions)

    if args.cmd == "search":
        query = Question("query", args.title, args.body, args.tags)
        print(json.dumps(model.predict(query, k=args.k), indent=2))
    else:
        by_id = {q.id: q for q in questions}
        pairs = [(by_id[d], o) for d, o in dup_pairs if d in by_id and o in by_id]
        print(f"labelled duplicate pairs: {len(pairs)}")
        print(f"recall@{args.k} with default weights {model.weights}: {model.recall_at_k(pairs, args.k):.3f}")
        if args.tune:
            print("tuned:", model.tune_weights(pairs, k=args.k))


if __name__ == "__main__":
    main()
