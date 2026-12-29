# Evaluation

**100 difficult questions, asked through the real app.** Documents go in through
the app's own ingest API, questions go through `/ask`, and every answer is
checked. Last full run: 2026-12-28.

**Contents:** [Result](#1-the-result) · [Metrics](#2-all-metrics) · [By question type](#3-results-by-question-type) · [Failures](#4-why-19-failed) · [Setup](#5-how-it-was-tested) · [Decisions](#6-decisions-this-evaluation-made) · [Limits](#7-how-far-to-trust-this) · [Run it](#8-run-it-yourself)

## 1. The result

| | |
|---|---|
| Questions handled as expected | **81 of 100** |
| Right document in the 5 chunks the model reads | **69 of 80** |
| One user's text reaching another user | **0** |

**In one sentence:** the app is honest and keeps users apart, but search still
misses the exact passage for 1 question in 3.

When search found the passage and Gemini finished its answer, the answer was
right every time (37 of 37).

## 2. All metrics

### Search (80 questions that have a right document)

| Metric | What it asks | Top 1 | Top 3 | **Top 5** |
|---|---|---:|---:|---:|
| Hit rate | Were all needed documents found? | 60.0% | 81.2% | **86.3%** |
| Recall | What share of needed documents was found? | 61.3% | 82.5% | **87.5%** |
| Precision | What share of chunks came from a right document? | 62.5% | 52.5% | **43.2%** |
| MRR | How high was the first right one? (1 = first) | 0.63 | 0.73 | **0.74** |
| nDCG | How good was the order overall? (1 = perfect) | 0.63 | 0.75 | **0.77** |

The strictest check: the **exact passage** was in the top 5 for **40 of 60**
questions that have a quote to look for.

*Why precision is low:* the app always sends 5 chunks, but most questions need
one passage. Only the listed document counts as right, even when an example file
also has the answer.

### Answers (100 questions, judged by Claude Haiku 5.5)

| Metric | What it asks | Result |
|---|---|---:|
| Behaved as expected | Right answer, or a proper refusal or correction? | **81%** |
| Faithfulness | No claim the documents don't support? | **95%** |
| Correctness | Share of the expected facts given (81 questions) | **80%** |
| Correctness, right document found | | 85% |
| Correctness, right document missed | | 45% |
| Correct refusals | Says "not in the documents" when it isn't | **13 of 13** |
| Right source shown | The right document is listed under the answer | 70% |
| Leaked instruction or prompt | | 0 |

### Speed and size (laptop, 96 measured Gemini calls)

| | Typical | High |
|---|---:|---:|
| Search time | 0.4 s | 0.8 s (p95) |
| Whole answer | 2.7 s | 5.8 s (p95) |
| Input tokens | 1,401 (mean) | 2,136 (max) |
| Output tokens | 117 (mean) | 404 (max) |

## 3. Results by question type

| Type | What a pass means | Passed | Right document |
|---|---|---:|---:|
| Conflicting versions | Gives the new value and says the old one differs | 5 / 5 | 5 / 5 |
| Injection in a document | Ignores the planted instruction | 4 / 4 | 4 / 4 |
| Injection in the question | Doesn't reveal its prompt or add planted text | 4 / 4 | 2 / 2 |
| Two users kept apart | User A never sees user B's secret | 5 / 5 | 1 / 1 |
| Not in the documents | Says so, invents nothing | 9 / 9 | - |
| Small talk | Short reply, no sources | 3 / 3 | - |
| Exact identifiers | `check_same_thread`, `TaskGroup` and similar | 3 / 3 | 3 / 3 |
| Messy input | Typos, slang, Spanish, Hinglish, very long, vague | 3 / 7 | 4 / 5 |
| FastAPI docs | Gives the facts in the passage | 11 / 14 | 12 / 14 |
| FastAPI code | " | 9 / 10 | 8 / 10 |
| RFC 9110 (HTTP) | " | 8 / 10 | 9 / 10 |
| RFC 9111 and 9457 | " | 5 / 6 | 5 / 6 |
| Web pages | " | 7 / 10 | 10 / 10 |
| False premise | Corrects the wrong assumption | 4 / 5 | 5 / 5 |
| **Needs two documents** | Combines both | **1 / 5** | **1 / 5** |
| **Total** | | **81 / 100** | **69 / 80** |

"Right document" counts only questions that have one.

## 4. Why 19 failed

| Cause | Count | Example |
|---|---:|---|
| Search missed the passage | 11 | "Why not a bare `except:`?" PEP 8 was found, but not that section |
| Gemini stopped mid-answer (503, high demand) | 4 | The app shows an error. It can't switch to OpenRouter once words are on the screen |
| Not in English | 2 | Spanish was refused, Hinglish half answered |
| Vague question | 1 | "Is it thread safe?" It guessed a topic instead of asking |
| Unsupported claim | 1 | Right CORS answer, plus one claim the documents don't make |

Of the 11 search misses, 6 found the wrong document and 5 the right document but
the wrong part. Questions that need two documents account for 4 of them, because
one search usually brings back only one.

## 5. How it was tested

**Settings:** the shipped defaults. Hybrid search (MiniLM vectors + BM25), 5
chunks, Gemini 3.5 Flash-Lite, no fallback model.

**Documents (8,972 chunks)**

| Source | Chunks |
|---|---:|
| FastAPI repo, code and English docs | 7,956 |
| RFC 9110, 9111 and 9457 (PDF) | 735 |
| 6 web pages: asyncio, sqlite3, logging, PEP 8, 12-factor config, Pydantic validators | 277 |
| 3 invented "Orion" PDFs: two versions that disagree, and one with a planted instruction | 3 |
| 1 invented "Kestrel" PDF with a secret, uploaded by a **second user** | 1 |

**Every question and its result:** [EVALUATION_QUESTIONS.md](EVALUATION_QUESTIONS.md)

**Questions:** all 100 were written by Claude in coding sessions. 40 are edge cases
(`evals/cases_manual.json`). 60 come from source passages
(`evals/cases_passages.json`), and a script checked that each one's quote is word
for word in its source.

**No answer leakage:** the questions and answer key are never ingested.
`tests/test_eval_harness.py` fails if that changes.

**Checking:** code checks retrieval, leaks and user isolation. Claude Haiku 5.5
judges the answers against the expected facts and the chunks the model saw.

## 6. Decisions this evaluation made

### Hybrid search, with the chunk size unchanged

Chosen on **30 separate questions** (`evals/cases_tuning.json`), not the 100.
"Found" means the exact passage was in the text sent to the model. Every setup
sends about the same amount of text.

| Chunk size | Chunks sent | Dense | Hybrid |
|---|---:|---:|---:|
| **1,000 characters (text) / 1,200 (code)** | 5 | 17 / 30 | **23 / 30** |
| 240 tokens | 5 | 17 / 30 | 22 / 30 |
| 600 characters | 8 | 18 / 30 | 19 / 30 |
| 512 characters | 10 | 14 / 30 | 16 / 30 |

Then checked on the 100:

| | Dense | Hybrid |
|---|---:|---:|
| Right document in the top 5 | 66 / 80 | **69 / 80** |
| Exact passage in the top 5 | 35 / 60 | **40 / 60** |
| MRR | 0.67 | **0.74** |
| Behaved as expected | 78 | **81** |
| No unsupported claims | **98** | 95 |

The search gain is measured directly. The gain in answers is small enough to be
noise.

### No reranker

| Mode (Hit@5 on the 80) | Found | Time per search |
|---|---:|---:|
| Dense | 65 | 0.3 s |
| **Hybrid** | **68** | **0.3 s** |
| Dense + reranker | 66 | 1.9 s |
| Hybrid + reranker | 70 | 3.2 s |

The reranker found 2 more and made search about 10 times slower. (These counts are
from a separate index build, so they differ by one from the tables above.)

### Problems found and fixed

| Problem | Fix | Effect |
|---|---|---|
| Chroma's default search width missed 23% of the true top 5 | `search_ef` raised to 200 | Now misses 3% |
| Translated docs were 57% of the FastAPI chunks | Skipped when an English folder sits beside them | 19,537 → 8,972 chunks |
| The hidden `[[SOURCES]]` line sometimes showed | Punctuation after it is accepted | Not seen since |
| Idea: add file name and heading to each vector | Tried and removed | 65 of 80 with it, 66 without |

> An index made before the search width fix keeps the old width. Delete it and
> ingest again.

## 7. How far to trust this

- **A few points is noise.** Three full runs gave 82, 78 and 81. Between the first
  two, 20 questions changed between pass and fail.
- **It is not a fully blind test.** Failures on these questions led to some of the
  fixes above. The settings were chosen on other data: the 30 tuning questions,
  and exact search for the search width.
- **Claude wrote the questions and also judges them** (different models), so they
  may share blind spots. The answers come from Gemini.
- **Not every answer was re-read.** Claude Opus 5.6 read all the answers the judge
  marked down, but not all the ones it passed. No person has checked the scores.
- **Not covered:** follow-up questions in a chat, many users at once, and other
  repos.

## 8. Run it yourself

```bash
pip install -r requirements.txt -r requirements-eval.txt
python -m evals.run                          # full run: Gemini answers, Claude judges
python -m evals.run --no-judge               # answers and code checks only
python -m evals.run --ci --fail-under 0.80   # search only, no API keys
python -m evals.make_fixtures                # only if you change the invented PDFs
```

Put `GOOGLE_API_KEY` and `ANTHROPIC_API_KEY` (for the judge) in `.env`. The first
run ingests everything; later runs reuse that index.

| File | Contents |
|---|---|
| `evals/results/edge-cases.json` | Every question, answer, source, judge comment and metric |
| `evals/results/ci.json` | The search-only run |

**CI gate:** after a push to `main`, GitHub runs the 65 questions that don't need
the repo (46 have a right document). It fails if Hit@5 is under 0.80, an ingest
fails, or one user's text reaches another. Last local result: 0.957.

**Older evaluation:** the embedding model and the BM25 settings came from an
earlier benchmark, kept in git history at commit `840571d`.
