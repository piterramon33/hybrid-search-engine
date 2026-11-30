"""Passages and evaluation questions, loaded from JSON Lines files."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    id: str
    kind: str
    title: str
    text: str

    @property
    def indexed_text(self) -> str:
        """The string both indexes see. Title and body, because codes live in titles."""
        return f"{self.title}. {self.text}"


@dataclass(frozen=True)
class Question:
    id: str
    category: str
    question: str
    gold: tuple[str, ...]


def _read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_passages(path: str | Path) -> list[Passage]:
    passages = [Passage(**record) for record in _read_jsonl(Path(path))]
    seen: set[str] = set()
    for passage in passages:
        if passage.id in seen:
            raise ValueError(f"duplicate passage id: {passage.id}")
        seen.add(passage.id)
    return passages


def load_questions(path: str | Path) -> list[Question]:
    return [
        Question(r["id"], r["category"], r["question"], tuple(r["gold"]))
        for r in _read_jsonl(Path(path))
    ]
