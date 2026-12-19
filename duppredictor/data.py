"""Loading questions from CSV files or a Stack Exchange data dump (Posts.xml)."""
import csv
import xml.etree.ElementTree as ET

from .model import Question
from .preprocess import parse_tags


def load_csv(path: str) -> tuple[list[Question], list[tuple[str, str]]]:
    """CSV columns: id, title, body, tags, duplicate_of (empty if not a duplicate).

    Returns (questions, [(duplicate_id, original_id), ...]).
    """
    questions, dup_pairs = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            questions.append(Question(row["id"], row["title"], row.get("body", ""), parse_tags(row.get("tags", ""))))
            if row.get("duplicate_of"):
                dup_pairs.append((row["id"], row["duplicate_of"]))
    return questions, dup_pairs


def load_posts_xml(path: str, limit: int | None = None) -> list[Question]:
    """Read questions (PostTypeId=1) from a Stack Exchange dump's Posts.xml.

    Duplicate links live in PostLinks.xml (LinkTypeId=3); see load_post_links.
    """
    questions = []
    for _, elem in ET.iterparse(path, events=("end",)):
        if elem.tag == "row" and elem.get("PostTypeId") == "1":
            questions.append(
                Question(elem.get("Id"), elem.get("Title", ""), elem.get("Body", ""), parse_tags(elem.get("Tags", "")))
            )
            if limit and len(questions) >= limit:
                break
        elem.clear()
    return questions


def load_post_links(path: str) -> list[tuple[str, str]]:
    """(duplicate_id, original_id) pairs from PostLinks.xml (LinkTypeId=3 means duplicate)."""
    pairs = []
    for _, elem in ET.iterparse(path, events=("end",)):
        if elem.tag == "row" and elem.get("LinkTypeId") == "3":
            pairs.append((elem.get("PostId"), elem.get("RelatedPostId")))
        elem.clear()
    return pairs
