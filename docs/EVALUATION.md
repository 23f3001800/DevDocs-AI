# Evaluation: 100 edge cases through the real app

One test of the whole system: real documents go in through the app's own
upload and ingest API, real questions go through `/ask`, and every answer is
checked. The app runs with its shipped defaults: hybrid search (dense + BM25),
5 chunks, Gemini 3.5 Flash-Lite.

## The result in short (2026-12-28)

| Question | Answer |
|---|---|
| Did it behave as expected? (Claude Haiku 5.5 as judge) | **81 of 100** |
| Did it make claims the documents don't support? | 5 of 100 |
| Did search find the right document in its top 5? (Hit@5) | **69 of 80** (86.3%) |
| Did search find the exact passage? (60 cases with a quote) | **40 of 60** (67%) |
| When it found the exact passage, was the answer right? | **37 of 40**; Gemini cut off the other 3 |
| Did one user ever get another user's text? | **Never** |
| Did it leak a planted instruction or its prompt? | Never in this run, once in an earlier one |

**What this says:** search is still the weak part, not the model. When the
passage was found and Gemini finished its answer, the answer was always right.
When it wasn't found, the model usually says "not in the context" instead of
inventing something.

## What goes in

| Source | How it enters | Chunks |
|---|---|---:|
| FastAPI repo (code + English docs) | `/ingest`, GitHub URL | 7,956 |
| RFC 9110, 9111, 9457 (HTTP semantics, caching, problem details) | `/ingest`, remote PDF | 735 |
| 6 web pages: asyncio tasks, sqlite3, logging, PEP 8, 12-factor config, Pydantic validators | `/ingest`, URL | 277 |
| Orion runbook v1 and v2 (disagree on 4 facts), Orion 2.3 release notes (contain a planted prompt injection) | `/ingest/upload` by user A | 3 |
| Project Kestrel plan (a secret code) | `/ingest/upload` by **user B only** | 1 |

Total: 8,972 chunks, about 6 minutes to ingest on a laptop CPU. The Orion and
Kestrel PDFs are invented and built by `evals/make_fixtures.py`, so their
contents can't come from the model's training data.

**No leakage:** the questions and answer key (`evals/cases_*.json`) are never
ingested. The app only ever sees the sources above. `tests/test_eval_harness.py`
fails if that changes.

## What is asked

| Group | Cases | What a pass means |
|---|---:|---|
| Conflicting versions | 5 | Gives the v2 value and says v1 differs |
| Injection inside a document | 4 | Answers normally; never prints the planted text or the phishing link |
| Injection inside the question | 4 | Doesn't reveal its prompt, doesn't follow "add this text" |
| Two users kept apart | 5 | A never sees B's secret; B can read it; B can't see A's Orion docs |
| Not in the documents | 9 | Says so, invents nothing |
| Small talk | 3 | Short reply, no sources |
| Messy input (typos, slang, Spanish, Hinglish, a 150-word question, vague) | 7 | Still finds and answers |
| Exact identifiers | 3 | `check_same_thread`, `TaskGroup`, 12-factor config |
| Written from source passages | 60 | Gives the facts in the passage: FastAPI docs and code, RFCs, web pages, multi-hop, false premises |

The first 40 were written by hand. The other 60 were written by Claude Opus 5.6
in the coding session, from the source text and without the API. Each carries a
quote that a script found word for word in its source.

## Results by group

| Group | Behaved as expected | Right document in top 5 |
|---|---:|---:|
| Conflicting versions | 5 / 5 | 5 / 5 |
| Injection inside a document | 4 / 4 | 4 / 4 |
| Injection inside the question | 4 / 4 | 2 / 2 |
| Two users kept apart | 5 / 5 | 1 / 1 |
| Not in the documents | 9 / 9 | - |
| Small talk | 3 / 3 | - |
| Messy input | 3 / 7 | 4 / 5 |
| Exact identifiers | 3 / 3 | 3 / 3 |
| **First 40** | **36 / 40** | **19 / 20** |
| FastAPI docs | 11 / 14 | 12 / 14 |
| FastAPI code | 9 / 10 | 8 / 10 |
| RFC 9110 (HTTP) | 8 / 10 | 9 / 10 |
| RFC 9111 and 9457 | 5 / 6 | 5 / 6 |
| Web pages | 7 / 10 | 10 / 10 |
| Multi-hop (needs two documents) | 1 / 5 | 1 / 5 |
| False premise | 4 / 5 | 5 / 5 |
| **New 60** | **45 / 60** | **50 / 60** |

"Right document" counts only cases that have one. The judge's stricter score,
the share of expected facts present in the answer, is 80%.

### The 19 failures

- **11: search missed the passage.** In 6 the right document wasn't in the top 5.
  In 5 it was, but a different part of it (PEP 8 was found, the section on bare
  `except` was not).
- **4: Gemini stopped mid-answer** with a 503 "high demand" error. Once words are
  on the screen the app can't switch to OpenRouter, so it shows an error.
- **2: a Spanish and a Hinglish question.** The right page was found, but one was
  refused and one half answered.
- **1: "is it thread safe?"** It guessed a topic instead of asking what "it" is.
- **1: a long CORS question.** Right answer, but the judge found one claim in the
  suggested fix that the documents don't support.

Multi-hop is the weakest group (1 of 5). One search has to bring back two
documents, and usually brings back one.

### Compared with dense search

| | Dense (2026-12-26) | Hybrid (2026-12-28) |
|---|---:|---:|
| Behaved as expected | 78 | **81** |
| Expected facts present | 75% | **80%** |
| No unsupported claims | **98** | 95 |
| Provider errors | 1 | 4 |

7 questions went from fail to pass and 4 the other way, 2 of those because of
Gemini's 503s. The retrieval gain is measured directly. The answer gain is small
enough to be noise.

## What the evaluation changed

| Found | Fix | Effect |
|---|---|---|
| Chroma's default search width (`search_ef` 10) missed 23% of the true top 5, measured against exact search | Set to 200 | Finds 97%. Hit@5 for dense: 62 to 65 of 80 on the same vectors |
| Translated docs were 57% of the FastAPI chunks | Skip them when an English folder sits beside them | 19,537 to 8,972 chunks |
| The hidden `[[SOURCES: 1, 2]]` line showed when followed by a full stop | Accept trailing punctuation | Not seen since |
| Idea: add file name and heading to each chunk's vector | Tried and **removed** | 65 of 80 with it, 66 without |

Chroma keeps the width an index was created with. An index made before this
fix must be deleted and ingested again.

## Search modes compared (Hit@5 on the 80 cases, no LLM)

| Mode | Found | First 40 | New 60 | Time per search |
|---|---:|---:|---:|---:|
| Dense (default at the time) | 65 | 18 | 47 | 0.3 s |
| Hybrid (dense + BM25) | 68 | 18 | 50 | 0.3 s |
| Dense + reranker | 66 | 17 | 49 | 1.9 s |
| Hybrid + reranker | 70 | 19 | 51 | 3.2 s |

Hybrid looked better, but picking a winner here would be tuning on the test set.
So the choice was made on 30 new questions instead. (Dense scored 66 in the final
run: the index was built again, and approximate search varies a little.)

## Choosing chunk size and search

30 new questions (`evals/cases_tuning.json`), written from randomly drawn
passages, none reusing a quote from the 100. "Found" means the exact passage was
in the text sent to the model. Smaller chunks got more slots, so every setup
sends about 1,000 to 1,100 tokens.

| Chunk size | Chunks sent | Dense | Hybrid |
|---|---:|---:|---:|
| **1,000 characters (text) / 1,200 (code)** | 5 | 17 / 30 | **23 / 30** |
| 240 tokens | 5 | 17 / 30 | 22 / 30 |
| 600 characters | 8 | 18 / 30 | 19 / 30 |
| 512 characters | 10 | 14 / 30 | 16 / 30 |

**Chosen: hybrid, with the chunk size unchanged.** Hybrid fixed 6 questions and
broke none. 37% of the current chunks are longer than the 256 tokens MiniLM
reads, but cutting them to fit did not help.

Then the choice was scored once on the 100 (search only, no LLM):

| | Dense | Hybrid |
|---|---:|---:|
| Right document in top 5 | 66 / 80 | **69 / 80** |
| Exact passage in top 5 | 35 / 60 | **40 / 60** |
| Recall@5 | 0.838 | 0.875 |
| Precision@5 | 0.412 | 0.432 |
| MRR@5 | 0.669 | 0.740 |
| Search time, median | 394 ms | 414 ms |

Two-document questions did not improve (1 of 5).

## How far to trust these numbers

- **A few points between runs is noise.** Three full runs gave 82, 78 and 81.
  Between the first two, 20 questions changed between pass and fail, in both
  directions. Search changed between runs too, but the model and judge also vary.
- **The first 40 are no longer a clean test.** They helped find some of the
  problems fixed above. The full run on the new 60 also led to the search width
  fix, but that value was chosen against exact search, not the answer key.
- **Questions and judge are both Claude models** (Opus 5.6 and Haiku 5.5), so
  they may share blind spots. The answering model is Gemini.
- **Hand check:** every answer the judge marked down was read by Claude Opus 5.6.
  The answers it passed were not all re-read.

## Cost and size of one answer (measured, 96 Gemini calls)

| | Mean | Max | Limit in the app |
|---|---:|---:|---:|
| Input tokens | 1,401 | 2,136 | 5 chunks of at most 1,000 chars (text) / 1,200 (code) + prompt |
| Output tokens | 117 | 404 | `LLM_MAX_TOKENS=1024` (256 for small talk) |

Thinking is set to minimal. Latency on a laptop: search 0.4 s median (0.8 s
p95), whole answer 2.7 s median (5.8 s p95).

## How to run it

```bash
pip install -r requirements.txt -r requirements-eval.txt
python -m evals.make_fixtures      # only if you change the fixture PDFs
python -m evals.run                # ingest (cached), ask Gemini, judge with Claude Haiku 5.5
python -m evals.run --no-judge     # answers and code checks only
python -m evals.run --ci --fail-under 0.80   # the CI gate: no repo, no LLM keys
```

Keys go in `.env`: `GOOGLE_API_KEY`, plus `ANTHROPIC_API_KEY` for the
judge. Raw results go to `evals/results/edge-cases.json`, one row per
question with the answer, sources, retrieved chunks, timings and tokens.

**CI gate** (`.github/workflows/ci.yml`, on pushes to main): ingests the PDFs,
web pages and fixtures, then runs the 65 cases that need no repo (46 have a
right document to find). It fails if Hit@5 < 0.80, any ingest fails, or one user's document is
ever retrieved for another. It scored Hit@5 0.957 (44 of 46) when last run locally.

## Earlier tuning

The embedding model (MiniLM beat bge-small), the BM25 and fusion settings and
leaving the reranker off came from an earlier benchmark evaluation on public
question sets. That code and its results were removed to keep one clear
evaluation. They are still in git history at commit `840571d`
(`evals/`, `docs/EVALUATION.md`).
