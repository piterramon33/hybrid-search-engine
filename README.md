# Hybrid Search + Reranking Engine

[![CI](https://github.com/piterramon33/hybrid-search-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/piterramon33/hybrid-search-engine/actions/workflows/ci.yml)

**[Explore the results question by question](https://piterramon33.github.io/hybrid-search-engine/)**:
see what vector search, hybrid search and exact-match routing each returned for every
test question, side by side.

A retrieval engine that runs keyword search (BM25) and vector search over the same
passages, merges the two rankings with reciprocal rank fusion, and reranks the top
candidates with a cross-encoder. It ships with a 50-question evaluation that compares
every stage against vector search alone, on accuracy and on latency.

## The result

I expected hybrid search to find the right passage more often than vector search alone.
**With fusion alone, it did not.** Vector search and hybrid search both put the right
passage in the top 5 for 44 of 50 questions; what changed is *which* questions each one
answers and how high the right passage ranks. Adding look-alike fault codes then exposed
a weakness: reciprocal rank fusion buries an exact code match that BM25 ranks first.

**One change on top of fusion does beat vector search.** Sending passages that contain a
rare identifier from the query straight to the top
([exact-match routing](#exact-match-routing-a-fix-for-the-buried-identifier)) takes
tuned RRF to 46/50 at every corpus size tested, against 43 to 44 for vector search. That
rule was designed after seeing the failure it fixes, so treat the two-question margin as
a promising result rather than a measured effect; its section explains how it was checked.

The numbers below are the main evaluation, before either of those follow-up tests.

| Setup | Recall@5 | MRR@5 | Right passage at rank 1 | Median latency | p95 latency |
|---|---|---|---|---|---|
| Vector only (baseline) | 44/50 | 0.751 | 32/50 | 32 ms | 39 ms |
| BM25 only | 38/50 | 0.694 | 32/50 | 0.4 ms | 0.7 ms |
| Hybrid, plain RRF | 44/50 | 0.744 | 32/50 | 33 ms | 40 ms |
| Hybrid, tuned RRF | 44/50 | 0.781 | 35/50 | 33 ms | 40 ms |
| Vector + rerank top 50 | 43/50 | 0.804 | 38/50 | 1.5 to 2.2 s | 1.9 to 3.9 s |
| Hybrid + rerank top 20 | 43/50 | 0.804 | 38/50 | 0.6 to 1.0 s | 0.9 to 3.5 s |
| Hybrid + rerank top 50 | 43/50 | 0.804 | 38/50 | 1.2 to 1.3 s | 1.8 to 2.8 s |

Accuracy was identical across two full runs. Latency was not, because the laptop was
running other work at the time. The first four rows show the second run (in the first,
the same medians were 35 to 46 ms). The reranked rows show the range of the two runs;
treat them as an order of magnitude. Full numbers: [results/summary.md](results/summary.md),
which is the second run only, so do not read its reranker latencies as a ranking of the
reranked setups. The first run is in `results/eval_test_run1.json`; it used the same
query instruction, though its metadata block does not record it.

What the numbers support:

- **Hybrid does not beat vector on recall@5 here.** It is a tie at 44/50. With 50
  questions, a difference of one or two questions is not a difference.
- **Hybrid fixes the questions vector search gets wrong on exact codes and rare terms**,
  and plain RRF pays for it on paraphrased questions. The gains and losses cancel out.
- **That fix does not survive a larger set of look-alikes.** With 505 more fault codes,
  BM25 still ranks `F-021` first, but plain RRF drops it out of the top 5. See the
  [fault-code test](#fault-code-test-where-fusion-buries-the-right-answer).
- **One change does beat vector search: exact-match routing.** Putting passages that
  contain a rare identifier from the query first, before fusion, takes tuned RRF to
  46/50 at every corpus size tested, against 43 to 44 for vector search. That rule was
  designed after seeing these failures; see
  [exact-match routing](#exact-match-routing-a-fix-for-the-buried-identifier) for what
  that does and does not prove.
- **Reranking improves ordering, not coverage.** The right passage is first for 38
  questions instead of 32 and MRR rises from 0.751 to 0.804, but recall@5 drops by one
  and the reranker costs roughly 20 to 70 times the latency on a CPU.
- **Adding BM25 and fusion costs about 1 ms** (0.7 ms for the keyword search, 0.1 ms for
  the fusion). Almost all the latency of the non-reranked setups is embedding the query.

![Accuracy against latency](results/accuracy_vs_latency.png)

## Where each one wins

Recall@5 by question type (hits / questions):

| Setup | Exact codes | Rare terms and names | Paraphrased questions | Code plus description |
|---|---|---|---|---|
| Vector only (baseline) | 13/14 | 9/10 | 14/16 | 8/10 |
| BM25 only | **14/14** | **10/10** | 7/16 | 7/10 |
| Hybrid, plain RRF | **14/14** | **10/10** | 12/16 | 8/10 |
| Hybrid, tuned RRF | 13/14 | 9/10 | 14/16 | 8/10 |
| Hybrid + rerank (20 or 50) | **14/14** | **10/10** | 13/16 | 6/10 |

![Recall by question type](results/recall_by_category.png)

**BM25 wins on identifiers.** It answered all 24 code and rare-term questions with the
right passage at rank 1. Vector search missed two of them:

- *"What does fault F-021 mean on the drive?"* Vector search returned five other fault
  codes (`F-051`, `F-022`, `F-011`, `F-042`, `F-041`). The right one was at rank 12. To
  an embedding model, sixteen passages that all say "Code F-0xx on VF series drives"
  look alike. BM25 matched the token `f-021` and ranked it first.
- *"When is a dV/dt filter required?"* Vector search returned a digital input module,
  the article on changing filter elements and a drive release note. BM25 found the one
  passage that contains `dV/dt`.

**Vector search wins on paraphrase.** BM25 found 7 of 16. A question like *"How long do
I have to send back something I bought but never used?"* shares no useful word with a
passage titled "Returns policy" that says "sent back within 30 days", so BM25's top
result was the repair service article. Vector search ranked the returns policy first.

**Plain RRF inherits both behaviours, including BM25's noise.** It took all 24 identifier
questions but dropped to 12/16 on paraphrase: when BM25 has nothing relevant to say, its
top results still get half the vote and push the right passage down. Question by
question against vector only, plain RRF ranked the right passage higher on 10 questions
and lower on 7.

**The reranker is the best at ordering and the worst on mixed questions.** For *"The
HX-40C shakes badly on its baseplate since we reconnected the pipes"*, vector search had
the vibration article first. The reranker replaced the whole top 5 with `HX-40` pump and
seal-kit passages, because they contain the code from the question. The same thing
happened to *"Does the PT-016-L need a shielded cable for IO-Link?"*. A cross-encoder
trained on web search rewards the passage that repeats the query's most distinctive
token, and a catalogue has a dozen of those per code.

**Four questions were missed by every setup** (`t36`, `t38`, `t43`, `t48`). Three of
them have a product code or product word in the question and the answer in a general
article, so product passages crowd out the top 5. The per-question rankings are in
[results/eval_test.json](results/eval_test.json).

### What I take from it

- If users type codes, part numbers or names, vector search alone can silently return
  the wrong sibling, as it did for fault `F-021`. BM25 gets these right at every corpus
  size tested, but fusing it with RRF is not enough to keep them: once there are many
  look-alikes, passages that are mediocre in both lists outscore the one BM25 put first.
  Sending a query that contains a rare identifier to an exact match before any fusion
  fixed it here (see [exact-match routing](#exact-match-routing-a-fix-for-the-buried-identifier)),
  at the cost of moving the right answer from first to second place when a question
  names a product but asks about something else.
- If they mostly describe a problem in their own words, equal-weight fusion costs
  accuracy. Weight it, or decide per query whether the keyword leg gets a vote.
- A reranker is worth its latency when the first result matters most (an answer box, or
  one passage handed to an LLM). Its misses here were its own: the right passage was in
  the 50-candidate pool for 49 questions and it kept 43 of them in the top 5, so 6 of
  its 7 misses were passages it was given and ranked out. Against vector's top 5 it
  pulled two misses in (`t05`, `t24`) and pushed three hits out (`t39`, `t41`, `t44`).
  Giving it more candidates would not have helped; candidate recall was not the limit.
- Reranking 20 candidates gave the same rank for the right passage as reranking 50 on
  all 50 questions, with a median of 0.6 to 1.0 s instead of 1.2 to 1.3 s.

## Scale test: the same questions against 2,507 passages

After the main result I guessed that the tie was a small-corpus effect: with only 325
passages, vector search has few look-alikes to confuse, so its recall on exact codes
should fall as the catalogue grows while BM25's holds. I tested that, and **it did not
happen.**

[scripts/build_distractors.py](scripts/build_distractors.py) adds 2,182 catalogue
entries that follow the wording of the original ones: more sizes, more materials and
sister series of the same product families. The 50 test questions, their right answers,
the models and the fusion settings are unchanged. Only catalogue entries are added, and
none of them can be a second right answer to a test question (the two that ask for
a product by its properties have their combinations excluded, and a test enforces it).

Recall@5 on the 50 test questions, with MRR@5 in brackets:

| Setup | 325 passages | 1,000 passages | 2,507 passages |
|---|---|---|---|
| Vector only (baseline) | 44/50 (0.751) | 44/50 (0.747) | 44/50 (0.740) |
| BM25 only | 38/50 (0.694) | 38/50 (0.680) | 38/50 (0.680) |
| Hybrid, plain RRF | 44/50 (0.744) | 44/50 (0.759) | 44/50 (0.759) |
| Hybrid, tuned RRF | 44/50 (0.781) | 44/50 (0.771) | 44/50 (0.761) |
| Hybrid + rerank top 20 | 43/50 (0.804) | 43/50 (0.804) | 43/50 (0.779) |

![Recall as the catalogue grows](results/scale_recall.png)

- **Recall@5 totals did not move for any setup** across a 7.7-fold increase in corpus
  size. The reranked setup swapped one hit for another (it lost `t24` and gained `t39`);
  the others kept the same hits.
- **Only 8 of the 50 questions really test the hypothesis**, and vector search passed all
  of them. Those are the exact-code questions whose answer is in a product family that
  grew (`t01` to `t04`, `t07` to `t09`, `t11`). Vector search ranked the right passage
  first on all 8 at all three sizes. The largest corpus has 30 pumps of size 65 instead
  of 3; for *"What is the maximum head of the HX-65S pump?"* it still ranked `HX-65S`
  first, followed by `HX-65P`, `HX-65B`, `HX-65T` and `HX-65C`.
- **One question moved the way I expected.** *"Which stainless ball valve with an air
  actuator fits a DN50 line?"* asks for a product by its properties. Vector search had
  the right valve at rank 2 with 325 and 1,000 passages and at rank 5 with 2,507, while
  plain RRF moved it from rank 2 to rank 1. One question is an anecdote.
- **MRR drifted by at most 0.025.** Between the smallest and largest corpus, the right
  passage changed rank on 2 questions for vector search, 6 for plain RRF and 3 for the
  reranked setup. Plain RRF ends marginally ahead of vector on MRR (0.759 against
  0.740), which is a difference of a couple of questions and not a result.
- The 325-passage column reproduces the main evaluation rank for rank.

So the tie is not explained by the size of the product catalogue, at least up to 2,507
passages. The test has a blind spot: it grew the product families, where vector search
was already right, and not the fault codes, where it was wrong. The next section covers
that. Also not covered: catalogues of tens of thousands of entries, codes that appear
once in a long document instead of in the title and first sentence of a short passage,
and other embedding models.
Latency was recorded but is not reported here, because a single timed pass on a shared
machine was too noisy to compare across sizes. Numbers: [results/scale_summary.md](results/scale_summary.md)
and [results/scale_test.json](results/scale_test.json).

## Fault-code test: where fusion buries the right answer

**This test was designed after seeing the results above**, to stress the one exact code
vector search had missed. Read it as a targeted stress test, not as an independent
confirmation.

[scripts/build_fault_distractors.py](scripts/build_fault_distractors.py) adds 505 fault
codes in the same four families and the same wording as the original 46. Every code
number is new, and topics that could answer one of the 50 test questions are filtered
out by a list of banned terms that the tests enforce. Questions, right answers, models
and fusion settings are unchanged.

Recall@5 on the 50 test questions, with MRR@5 in brackets:

| Setup | 325 passages | 830 (+ fault codes) | 3,012 (+ fault codes and products) |
|---|---|---|---|
| Vector only (baseline) | 44/50 (0.751) | 44/50 (0.741) | 43/50 (0.730) |
| BM25 only | 38/50 (0.694) | 37/50 (0.687) | 37/50 (0.687) |
| Hybrid, plain RRF | 44/50 (0.744) | 42/50 (0.733) | 42/50 (0.753) |
| Hybrid, tuned RRF | 44/50 (0.781) | 44/50 (0.753) | 44/50 (0.766) |
| Hybrid + rerank top 20 | 43/50 (0.804) | 40/50 (0.780) | 41/50 (0.775) |

![Recall as fault codes are added](results/scale_faults_recall.png)

I expected vector search to lose hits and hybrid to hold. It went the other way: vector
search lost one hit, and only at the largest size (`t23`), while plain RRF lost two and
the reranked setup three as soon as the fault codes were added. Plain RRF lost the two
identifier questions that BM25 had been rescuing, and the reason is visible in where each step ranked the right passage
([results/fault_leg_ranks.json](results/fault_leg_ranks.json)):

| Question | Passages | Vector | BM25 | Plain RRF | Tuned RRF |
|---|---|---|---|---|---|
| *What does fault F-021 mean on the drive?* | 325 | 12 | **1** | 2 | 10 |
| | 830 | 44 | **1** | 11 | 27 |
| *When is a dV/dt filter required?* | 325 | 16 | **1** | 3 | 13 |
| | 830 | 49 | **1** | 6 | 29 |

- **Vector search did get worse on these two**, as guessed: the right passage fell from
  rank 12 to 44 and from 16 to 49. Recall@5 hides it, because both were already misses.
- **RRF rewards agreement over certainty.** With `k = 60`, first place in one list is
  worth 1/61 and fifteenth place is worth 1/75, barely less. A passage that is fifteenth
  in both lists therefore beats one that is first for BM25 and 44th for vector search.
  RRF sees only ranks, so it cannot tell that BM25's first place was an exact code match.
- **The reranker never saw them.** It reads the top 20 of the tuned fusion, where these
  passages are now at ranks 27 and 29. At 325 passages candidate recall was not the
  limit; here it is, with the right passage in the pool for 45 questions instead of 48.
- **The third hit the reranker lost was its own doing.** For *"The motor spins but
  nothing comes out after I switch it on"*, the right article was second in its pool and
  it preferred four of the new fault codes.
- **Tuned RRF kept its 44 hits** because it is nearly vector only: it had already missed
  both identifier questions at 325 passages.

Two or three questions out of 50 is a small difference, and I would not rank the setups
on it. The mechanism is arithmetic, though, and applies to any corpus with many
near-identical entries. All numbers: [results/scale_faults_summary.md](results/scale_faults_summary.md)
and [results/scale_faults.json](results/scale_faults.json). Latency was not measured in
this test.

## Exact-match routing: a fix for the buried identifier

**Designed after the fault-code test, to fix the two questions it lost.** That makes the
test-set numbers below in-sample for those two questions; the dev-set check after the
table is the out-of-sample evidence.

The rule ([bm25.py](src/hybridsearch/bm25.py), `exact_match=True` in
[engine.py](src/hybridsearch/engine.py)): if the query contains a compound identifier,
meaning letters or digits joined by `-`, `.` or `/` as in `F-021`, `2.4.1` or `dV/dt`,
and that identifier occurs in at most 3 passages, those passages go first, ordered by
BM25. Fusion and the reranker order everything after them. A compound that many
passages share, such as `m3/h` or `0.5`, is not treated as an identifier. The one
setting, 3 passages, was fixed before the first run and never changed. The routing is
off by default.

Recall@5 on the 50 test questions, with MRR@5 in brackets, at the three corpus sizes of
the fault-code test:

| Setup | 325 passages | 830 | 3,012 |
|---|---|---|---|
| Vector only (baseline) | 44/50 (0.751) | 44/50 (0.741) | 43/50 (0.730) |
| Hybrid, plain RRF | 44/50 (0.744) | 42/50 (0.733) | 42/50 (0.753) |
| ... + exact match | 44/50 (0.767) | 44/50 (0.763) | 44/50 (0.783) |
| Hybrid, tuned RRF | 44/50 (0.781) | 44/50 (0.753) | 44/50 (0.766) |
| ... + exact match | **46/50 (0.817)** | **46/50 (0.788)** | **46/50 (0.802)** |
| Hybrid + rerank top 20 | 43/50 (0.804) | 40/50 (0.780) | 41/50 (0.775) |
| ... + exact match | 43/50 (0.820) | 42/50 (0.820) | 43/50 (0.825) |

![Recall with and without exact-match routing](results/exact_match_recall.png)

The rows without exact matching reproduce the fault-code test rank for rank.

- **What it fixes:** questions that ask about one identifier. *What does fault F-021
  mean?*, *When is a dV/dt filter required?* and *What changed in HC firmware 2.4.1?*
  move to rank 1 in every hybrid setup and at every size, including the cases where
  fusion had pushed them out of the top 5.
- **What it costs:** questions that name a product but ask about something else. For
  *Does the PT-016-L need a shielded cable for IO-Link?* the product's own passage is
  pinned first and the article that answers it drops from rank 1 to 2. The same happens
  to *The HX-40C shakes badly...* with tuned RRF and to the HP-101 calibration question
  with the reranker. No hit was lost to this: the right passage stayed in the top 5
  every time.
- **Tuned RRF with exact match is the first setup here that beats vector search on
  recall@5**, by 2 or 3 questions out of 50. Those are the two identifier questions,
  plus `t23` at 3,012 passages, where vector search alone dropped a question that tuned
  RRF kept.
- **Exact matching does not help with codes written without a separator**, such as
  `DN50` or `CR2032`. The tokenizer keeps those as plain words, so they are never
  treated as identifiers.

**Out-of-sample check on the 30 dev questions**, which played no part in designing the
rule ([results/exact_match_dev.json](results/exact_match_dev.json)). The dev set is
easy: vector search alone finds 30/30 at 325 passages, so there is little to gain.
Recall@5 did not change for any setup. The ranks moved in the same two ways as on the
test set: code lookups (*What is F-042?*, *E-1010 error on the controller*, *E-2041
keeps appearing...*) moved up to rank 1, and one question that names a product but asks
about something else (*DM-008-16P overdoses because the tank sits above the injection
point*) dropped from rank 1 to 2. With the reranker at 830 passages, exact
matching moved one code lookup up and nothing down. This supports the rule doing what it was designed to do on
questions it was not designed around; with this few questions, it does not measure how
much it helps.

Numbers: [results/exact_match.json](results/exact_match.json).

## Fusion tuning

The fusion weight and the RRF constant `k` were tuned on a separate set of 30 dev
questions, never on the 50 test questions.

![Fusion tuning](results/fusion_tuning.png)

The grid picked a vector weight of 0.9 with `k = 10`. That setting is close to vector
search with BM25 as a tie-breaker, and it was chosen by a margin of one dev question, so
"tuned RRF" should be read as "nearly vector only". On the test set it kept vector's
recall and improved the rank of the right passage on 3 questions without lowering it on
any. The dev set also decided one other thing: the BGE embedding model documents an
instruction to prepend to queries, and using it raised vector-only MRR@5 on dev from
0.842 to 0.923, so it is on for every vector number reported here. The baseline is the
strongest version of vector search I could configure, not a strawman.

## How it works

```mermaid
flowchart LR
    Q[Query] --> B[BM25<br/>rank_bm25, code-preserving tokens]
    Q --> E[Embed query<br/>bge-small-en-v1.5]
    E --> V[Vector search<br/>Qdrant, cosine]
    B --> F[Weighted reciprocal<br/>rank fusion]
    V --> F
    F --> R[Cross-encoder rerank<br/>top 20 to 50]
    R --> T[Top 5]
```

- **One set of passages, two indexes.** Every passage is one record with one ID. BM25
  and Qdrant index the same string (title plus body) and return the same IDs.
- **The tokenizer keeps codes whole** ([text.py](src/hybridsearch/text.py)). `HX-65S`,
  `E-2042`, `2.4.1` and `EtherNet/IP` are single tokens, and their parts are indexed
  too. A tokenizer that splits on punctuation turns `HX-65S` into `hx` and `65s`, which
  match every pump in the family, and the keyword leg loses the one thing it is for.
  Accents are folded, so `Iliescu` finds `Ilieșcu`.
- **Fusion** ([fusion.py](src/hybridsearch/fusion.py)). A passage at rank `r` in a list
  scores `weight / (k + r)`, summed over both lists. Only ranks are used, so BM25 scores
  and cosine similarities never have to be put on the same scale.
- **Reranking** ([rerank.py](src/hybridsearch/rerank.py)). A cross-encoder reads the
  query and each candidate together and rescores them. It runs once per candidate, which
  is why it only sees a short list.
- **Vector store.** Qdrant runs in local in-memory mode, so there is nothing to install
  or start. Passage embeddings are cached on disk.

## Run it

Requires Python 3.11 to 3.13. The first run downloads two models (about 225 MB).

```bash
git clone https://github.com/piterramon33/hybrid-search-engine.git
cd hybrid-search-engine
python -m venv .venv
# Windows: .venv\Scripts\activate        macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

pytest                               # 61 tests, no models needed
python -m hybridsearch.tune          # fusion grid on the dev questions
python -m hybridsearch.evaluate      # all setups on the 50 test questions
python -m hybridsearch.scale         # the same questions at 325, 1,000 and 2,507 passages
python -m hybridsearch.scale --condition faults   # the same questions with 505 more fault codes
python scripts/fault_leg_ranks.py    # where each step ranked the right passage
python -m hybridsearch.exact_eval    # exact-match routing on the test questions
python -m hybridsearch.exact_eval --questions dev   # the same on the dev questions
python -m hybridsearch.charts        # charts and results/summary.md
python scripts/build_explorer.py     # docs/data.json for the results explorer
uvicorn hybridsearch.api:app         # API docs at http://127.0.0.1:8000/docs
```

```bash
curl -s http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "What does fault F-021 mean on the drive?", "mode": "hybrid", "top_k": 3}'
```

Each hit says where it stood in each leg, so you can see why it ranked where it did.
This is the response to the query above, trimmed:

```text
1  err:F-051   bm25_rank 3   vector_rank 1
2  err:F-021   bm25_rank 1   vector_rank 12
3  err:F-121   bm25_rank 6   vector_rank 9
timings_ms: embed 26.6, vector_search 1.6, bm25_search 0.8, fusion 0.1, total 29.2
```

| Endpoint | Purpose |
|---|---|
| `POST /search` | `query`, plus optional `mode` (`vector`, `bm25`, `hybrid`, `vector_rerank`, `hybrid_rerank`), `top_k`, `vector_weight`, `rrf_k`, `rerank_depth`, `exact_match` |
| `GET /health` | Corpus size, model names, available modes |

The API defaults to plain RRF (`vector_weight` 0.5, `rrf_k` 60), with exact matching
off; each hit says whether it was placed by an exact match. All three can be set per
request, and the first two also through `HYBRID_VECTOR_WEIGHT` and `HYBRID_RRF_K`. Other settings are in
[config.py](src/hybridsearch/config.py). The server has no authentication; keep it on
localhost or put it behind your own access control.

## How it was measured

- **Corpus.** 325 passages for a fictional industrial supplier: 168 catalogue entries,
  46 fault codes, 24 release notes, 69 help articles and 18 staff contacts. It is
  **synthetic**, generated by [scripts/build_corpus.py](scripts/build_corpus.py), and
  built to have what makes product search hard: families of near-identical passages
  that differ by one code and one number, next to prose articles.
- **Questions.** 50 test questions and 30 dev questions, each with the passage that
  should be found (three accept more than one). They were written and frozen before any
  retriever was run, and have not been edited since. The test set is 14 exact-code
  questions, 10 rare terms and names, 16 paraphrases and 10 that mix a code with a
  description.
- **Metrics.** Recall@5 is the share of questions with a right passage in the top 5.
  MRR@5 uses the same cutoff for every setup, so a reranked top 5 and an unreranked top
  5 are comparable. Both are unit-tested against hand-computed cases.
- **Latency.** Each setup is warmed up, then every question is timed 5 times (250
  samples). Model loading is excluded. CPU only: Intel laptop, PyTorch 2.15, no GPU.
- **Rerank cost.** The reranker is a local model, so its cost is compute: a mean of 0.6
  to 1.1 s per query for 20 candidates and 1.2 to 2.3 s for 50 on this machine. A hosted
  reranker would trade that for a usage fee. `python -m hybridsearch.cohere_eval` runs
  that comparison with Cohere Rerank and your own API key; it has not been run yet, so
  there are no Cohere numbers here.
- **Zero-result queries.** None, in any setup. BM25 returns nothing only when no query
  word occurs anywhere in the corpus, and every test question shares at least one word
  with some passage. That is a property of these questions, not evidence about the
  retrievers. The behaviour itself is covered by the tests: BM25 returns an empty list
  for an unknown term, and hybrid still answers from the vector leg.

## Limits

- **50 questions on one synthetic corpus.** The per-type rows have 10 to 16 questions
  each. They show a pattern, not a measured effect size.
- **I wrote the corpus and the questions.** The mix of question types sets the headline
  numbers: more code questions would favour BM25, more paraphrases would favour vectors.
- **The corpus is small.** The main evaluation uses 325 passages and the larger tests
  stop at 3,012. None of them says what happens at tens of thousands.
- **One embedding model and one reranker**, both small and general-purpose. A reranker
  tuned for the domain may not show the product-passage flooding seen here.
- **Latency was measured on a shared laptop.** Retrieval timings were stable across two
  runs; reranker timings varied by up to 2x.
- **Qdrant local mode** scans all vectors. It says nothing about the latency of a Qdrant
  server with an HNSW index at scale.
- **English only**, and the tokenizer treats `HX65S` and `HX-65S` as different tokens.

## Project layout

```text
data/corpus.jsonl            325 passages (generated by scripts/build_corpus.py)
data/eval/test.jsonl         50 test questions with gold passage IDs
data/eval/dev.jsonl          30 dev questions used for tuning
data/distractors.jsonl       2,182 extra catalogue entries for the scale test
data/fault_distractors.jsonl 505 extra fault codes for the fault-code test
src/hybridsearch/            text, bm25, vector, fusion, rerank, engine, api,
                             metrics, tune, evaluate, scale, exact_eval, charts,
                             cohere_eval
tests/                       61 tests with stand-in models (offline, a few seconds)
docs/                        the results explorer (GitHub Pages) and its data
results/                     eval_test.json, eval_test_run1.json, tuning_dev.json,
                             scale_test.json, scale_faults.json, fault_leg_ranks.json,
                             exact_match.json, exact_match_dev.json,
                             the summaries and the six charts
```

## License

MIT. See [LICENSE](LICENSE).
