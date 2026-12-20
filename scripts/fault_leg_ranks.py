"""Where each retriever, and each fusion, ranks the right passage before and after the
extra fault codes are added. Explains the hits lost in results/scale_faults.json.

Covers the test questions that a setup lost between 325 and 830 passages.

Run:  python scripts/fault_leg_ranks.py
"""

from __future__ import annotations

import json

from hybridsearch import config
from hybridsearch.corpus import load_passages, load_questions
from hybridsearch.engine import SearchEngine
from hybridsearch.fusion import weighted_rrf
from hybridsearch.vector import SentenceTransformerEmbedder

QUESTIONS = ("t05", "t24", "t26", "t29")


def main() -> None:
    data = config.ROOT / "data"
    base = load_passages(config.CORPUS_PATH)
    faults = load_passages(data / "fault_distractors.jsonl")
    questions = {q.id: q for q in load_questions(data / "eval" / "test.jsonl")}
    tuned = json.loads((config.RESULTS_DIR / "tuning_dev.json").read_text(encoding="utf-8"))["best"]
    fusions = {"plain_rrf": (0.5, 60), "tuned_rrf": (tuned["vector_weight"], tuned["rrf_k"])}
    embedder = SentenceTransformerEmbedder(config.EMBED_MODEL, config.QUERY_PROMPT)

    rows = []
    for passages in (base, base + faults):
        engine = SearchEngine(passages, embedder, cache_dir=config.CACHE_DIR / f"legs-{len(passages)}")
        for qid in QUESTIONS:
            question = questions[qid]
            gold = {i for i, p in enumerate(passages) if p.id in question.gold}
            query_vector = engine.vectors.embed_query(question.question)
            vector = [i for i, _ in engine.vectors.search(query_vector, len(passages))]
            bm25 = [i for i, _ in engine.bm25.search(question.question, len(passages))]

            def rank(order: list[int]) -> int | None:
                return next((r for r, i in enumerate(order, start=1) if i in gold), None)

            row = {"passages": len(passages), "id": qid, "question": question.question,
                   "vector": rank(vector), "bm25": rank(bm25)}
            for name, (weight, k) in fusions.items():
                legs = [vector[:config.CANDIDATES], bm25[:config.CANDIDATES]]
                row[name] = rank([i for i, _ in weighted_rrf(legs, [weight, 1 - weight], k=k)])
            rows.append(row)
            print({key: value for key, value in row.items() if key != "question"}, flush=True)
    out = config.RESULTS_DIR / "fault_leg_ranks.json"
    out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
