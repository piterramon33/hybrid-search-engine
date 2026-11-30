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


def test_scale_test_entries_cannot_answer_a_question():
    base = {p.id for p in load_passages(DATA / "corpus.jsonl")}
    extra = load_passages(DATA / "distractors.jsonl")
    assert len(extra) >= 2000
    assert len({p.id for p in extra}) == len(extra)
    assert not base & {p.id for p in extra}
    assert {p.kind for p in extra} == {"product"}
    gold = {g for name in ("test.jsonl", "dev.jsonl") for q in load_questions(DATA / "eval" / name) for g in q.gold}
    assert not gold & {p.id for p in extra}
    for passage in extra:
        text = passage.text.lower()
        # t45: only SK-HX100-K may claim resistance to amines and solvents.
        assert "amines" not in text
        assert not ("seal kit" in passage.title and "solvents" in text)
        # t50: only BV-50P may be a stainless, air-actuated DN50 ball valve.
        assert not ("316 stainless" in text and "pneumatic" in text and "size dn50," in text)


def test_dev_and_test_questions_do_not_overlap():
    test = {q.question.lower() for q in load_questions(DATA / "eval" / "test.jsonl")}
    dev = {q.question.lower() for q in load_questions(DATA / "eval" / "dev.jsonl")}
    assert not test & dev
    ids = [q.id for name in ("test.jsonl", "dev.jsonl") for q in load_questions(DATA / "eval" / name)]
    assert len(set(ids)) == len(ids)
