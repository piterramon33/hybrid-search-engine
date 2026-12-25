"""Build docs/data.json for the static results explorer (docs/index.html).

It reads the measured results in results/exact_match.json and keeps, for each of the
50 test questions, the top 5 of every setup at every corpus size, plus the title and
text of each passage that appears. Nothing is searched here: the explorer shows what
the evaluation measured.

Run:  python scripts/build_explorer.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    report = json.loads((ROOT / "results" / "exact_match.json").read_text(encoding="utf-8"))
    questions = read_jsonl(ROOT / "data" / "eval" / "test.jsonl")
    passages = {}
    for name in ("corpus.jsonl", "fault_distractors.jsonl", "distractors.jsonl"):
        for record in read_jsonl(ROOT / "data" / name):
            passages[record["id"]] = record

    setups = list(report["levels"][0]["setups"])
    labels = {key: setup["label"] for key, setup in report["levels"][0]["setups"].items()}
    used: set[str] = set()
    levels = []
    for level in report["levels"]:
        entry = {"passages": level["passages"], "setups": {}}
        for key in setups:
            setup = level["setups"][key]
            tops = {q["id"]: q["top"] for q in setup["per_question"]}
            for top in tops.values():
                used.update(top)
            entry["setups"][key] = {
                "hits": setup["hits"],
                "mrr": round(setup["mrr_at_5"], 3),
                "top": tops,
            }
        levels.append(entry)
    for question in questions:
        used.update(question["gold"])

    data = {
        "n": len(questions),
        "setups": [{"key": key, "label": labels[key]} for key in setups],
        "levels": levels,
        "questions": [
            {"id": q["id"], "category": q["category"], "question": q["question"], "gold": q["gold"]}
            for q in questions
        ],
        "passages": {
            pid: {"title": passages[pid]["title"], "text": passages[pid]["text"], "kind": passages[pid]["kind"]}
            for pid in sorted(used)
        },
    }
    out = ROOT / "docs" / "data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}: {len(questions)} questions, {len(used)} passages, "
          f"{out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
