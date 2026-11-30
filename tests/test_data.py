"""The shipped corpus and question sets are consistent with each other."""

from collections import Counter
from pathlib import Path

from hybridsearch.corpus import load_passages, load_questions

DATA = Path(__file__).resolve().parents[1] / "data"


def test_corpus_ids_are_unique_and_passages_are_complete():
    passages = load_passages(DATA / "corpus.jsonl")
    assert len(passages) >= 300
    assert len({p.id for p in passages}) == len(passages)
    assert all(p.title and p.text and p.kind for p in passages)


def test_test_set_has_50_questions_across_four_categories():
    questions = load_questions(DATA / "eval" / "test.jsonl")
    assert len(questions) == 50
    assert Counter(q.category for q in questions) == {
        "code": 14, "rare": 10, "paraphrase": 16, "mixed": 10,
    }


def test_every_gold_passage_exists():
    ids = {p.id for p in load_passages(DATA / "corpus.jsonl")}
    for name in ("test.jsonl", "dev.jsonl"):
        for question in load_questions(DATA / "eval" / name):
            assert question.gold, question.id
            assert set(question.gold) <= ids, f"{name} {question.id}: {question.gold}"


def test_dev_and_test_questions_do_not_overlap():
    test = {q.question.lower() for q in load_questions(DATA / "eval" / "test.jsonl")}
    dev = {q.question.lower() for q in load_questions(DATA / "eval" / "dev.jsonl")}
    assert not test & dev
    ids = [q.id for name in ("test.jsonl", "dev.jsonl") for q in load_questions(DATA / "eval" / name)]
    assert len(set(ids)) == len(ids)
