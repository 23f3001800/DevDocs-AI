# Evaluation

[← README](../README.md)

**Result in one line:** every retrieval setting was tuned on development benchmarks, then frozen and scored once on held-out test sets. The default is **dense search alone** (MiniLM, 1,000-char chunks). BM25 fusion tied it on dev (and edged it by about one point on test), and the cross-encoder reranker made results worse while costing seconds per query. On held-out StackOverflow questions, nDCG@10 rose from 0.60 to 0.85. Both are kept as switches (`RETRIEVAL_SPARSE`, `RERANK_MODE`), off by default.

## Data used

| Data | Role | Where |
|---|---|---|
| CQADupStack-android, 699 questions | Dev (tuning) | [mteb/cqadupstack-android](https://huggingface.co/datasets/mteb/cqadupstack-android) |
| StackOverflow-QA, 500 train questions | Dev (tuning) | [CoIR-Retrieval/stackoverflow-qa](https://huggingface.co/datasets/CoIR-Retrieval/stackoverflow-qa) |
| CQADupStack-webmasters, 506 questions | Test (scored once) | [mteb/cqadupstack-webmasters](https://huggingface.co/datasets/mteb/cqadupstack-webmasters) |
| StackOverflow-QA, 500 test questions | Test (scored once) | same dataset, separate questions |
| Fixture: 13 docs, 25 questions | CI gate | [`data/`](../data/) |
| Requests code and PDF, 25 questions | Outside check | [`output/pdf/`](../output/pdf/) |

## The rules that keep it honest

| Risk | Guard |
|---|---|
| Tuning on the test set | Tune on **DEV**, report once on **TEST**. DEV = CQADupStack-android (699 queries) + 500 StackOverflow-QA *train* queries. TEST = CQADupStack-webmasters (506 queries) + 500 StackOverflow-QA *test* queries (disjoint from train). |
| Calling noise a win | A change is adopted only if the paired-bootstrap **95% CI** of its nDCG@10 gain is entirely above 0. A tie keeps the simpler option. |
| Answer key in the index | The in-repo fixture PDF also holds its answer key. `scripts/build_eval_corpus.py` extracts only the 13 docs, and `tests/test_eval_integrity.py` fails CI if a question, answer or doc ID leaks into the corpus. (An earlier fixture table was inflated by exactly this leak; it has been withdrawn.) |
| Text-matching relevance | A hit is decided by each chunk's `doc_id` **metadata**, never by substrings. |
| A judge grading its own model | Answers come from GPT-4o-mini; the judge is **Claude Haiku 5.5**, a different model family. Its scores are checked against controls (below). |

nDCG@10 measures how high the right documents rank in the top 10 (1.0 = perfect). Hit@5 is the share of questions with a right document in the top 5.

## 1 · Every parameter, and why it has its value (DEV, 1,199 queries)

Settings were tuned one stage at a time (32 distinct configs in total), each stage starting from the previous winner. Full grid: [`evals/results/tuning.json`](../evals/results/tuning.json).

| Parameter | Old | Tried | **Now** | Evidence: Δ nDCG@10 [95% CI] |
|---|---|---|---|---|
| Embedding model | MiniLM-L6 | bge-small-en-v1.5 (with its query instruction) | **MiniLM-L6** | bge: −0.061 [−0.076, −0.047] |
| Chunk size (10% overlap) | 600 | 1,000 | **1,000** | +0.014 [+0.006, +0.023] |
| BM25 stop-words + stemming | off | Lucene stop list, then + Snowball stemmer | **on** | +0.016 [+0.006, +0.026] (stop-words alone: +0.007 [−0.000, +0.015]) |
| BM25 identifier splitting | — | `getElementById` → get, element, id | **off** | +0.002 [−0.006, +0.009]: noise |
| BM25 k1 / b | 1.5 / 0.75 | k1 ∈ {0.9, 1.2, 1.5} × b ∈ {0.4, 0.75} | **1.5 / 0.75** | best alternative −0.001 [−0.005, +0.002] |
| Fusion: RRF k, dense weight, depth | 60, 1.0, 20 | 3 × 3 × 2 grid | **10, 2.0, 50** | +0.023 [+0.017, +0.030] over default fusion |
| **Use BM25 at all** (hybrid vs dense) | on | tuned hybrid vs dense-only | **off** | hybrid −0.003 [−0.012, +0.005]: a tie, so the simpler one wins |
| **Reranker** | ms-marco cross-encoder | none / cross-encoder / cross-encoder fused with retrieval order | **none** | cross-encoder −0.086 [−0.102, −0.069]; fused −0.026 [−0.037, −0.015] |

How to read the key rows:

- **Why not hybrid?** BM25 got real improvements (stemming, tuned fusion), and on dev the best hybrid matched dense search but did not beat it. Under the rule, a tie keeps the simpler system: no second index, lock, or rebuild on every ingest. (On test, hybrid came out about one point higher; see section 2.)
- **Why no reranker?** `ms-marco-MiniLM` was trained on web-search queries. On developer Q&A it reorders good dense results into worse ones: StackOverflow nDCG fell from 0.833 to 0.657. It also costs ~2–4 s per query on this CPU.
- **Why MiniLM over bge-small?** bge-small usually ranks higher on public leaderboards, but it lost here by a clear margin even with its recommended query instruction. Without the instruction it is far worse (0.32 vs 0.44 on android).

## 2 · Held-out TEST, scored once (1,006 queries)

The frozen configs were scored once on data never used for tuning. Δ is the paired difference from the old default, with a 95% bootstrap CI.

| Config | Webmasters nDCG@10 | StackOverflow nDCG@10 | Hit@5 (W / SO) | Δ vs old: Webmasters | Δ vs old: StackOverflow | Rerank cost / query |
|---|---|---|---|---|---|---|
| Old default: hybrid + reranker, 600-char chunks | 0.374 | 0.601 | 0.45 / 0.68 | — | — | ~6.5 s |
| Dense + reranker | 0.393 | 0.661 | 0.49 / 0.77 | +0.020 [+0.004, +0.035] | +0.061 [+0.040, +0.081] | ~2.8 s |
| Hybrid, tuned (stemmed BM25, k=10, dense ×2) | **0.409** | **0.862** | 0.50 / 0.90 | +0.036 [+0.013, +0.058] | +0.261 [+0.229, +0.294] | 0 |
| **Dense only: new default** | 0.397 | 0.849 | 0.51 / 0.89 | +0.023 [−0.004, +0.050] | **+0.248 [+0.216, +0.281]** | **0** |

- **New vs old:** StackOverflow nDCG@10 rises from 0.60 to 0.85, and webmasters is equal or better. The reranker's seconds of CPU per query are gone.
- **The reranker is confirmed harmful on held-out data:** adding it to dense search drops StackOverflow from 0.849 to 0.661.
- **Hybrid edged dense on test** by +0.013 [+0.003, +0.023] pooled (per set: +0.012 and +0.013, each with a CI touching 0). On dev it was a tie (−0.003). The default was fixed on dev *before* the test run. Switching it now because of the test result would be tuning on the test set, so dense stays the default and the result is reported as-is. The honest reading: hybrid is worth about one nDCG point on some corpora, and `RETRIEVAL_SPARSE=true` turns it on.

Cost figures are cross-encoder time per query, measured on this laptop CPU. The old default reranks the union of 20 dense + 20 BM25 candidates (up to 600 chars each); dense + reranker reranks 20 candidates of up to 1,000 chars. Per-query results: [`evals/results/test.json`](../evals/results/test.json).

## 3 · In-repo fixture: 13 docs, 23 answerable questions

Hand-written docs, run through the real retriever in an isolated index. It has no StackExchange bias, but it is small.

| Config | Hit@1 | Recall@3 | Recall@5 | MRR | vs shipped (W / T / L) |
|---|---|---|---|---|---|
| **Dense** (shipped) | 0.913 | 0.833 | 0.876 | 0.935 | — |
| BM25 (stemmed) | 0.913 | 0.907 | 0.928 | 0.957 | 3W / 19T / 1L |
| Hybrid (RRF) | 0.957 | 0.854 | 0.907 | 0.957 | 2W / 21T / 0L |
| Dense + Rerank | 0.957 | 0.898 | 0.928 | 0.978 | 3W / 20T / 0L |
| Hybrid + Rerank | 0.957 | 0.898 | 0.928 | 0.978 | 3W / 20T / 0L |

W / T / L counts per-question wins, ties and losses on Recall@5 against the shipped config. Dense is last here, but every gap is 2–4 questions out of 23, too few to conclude anything. The fixture is the CI regression gate (fails below Recall@5 0.80), not a tuning signal.

## 4 · End-to-end answers, judged by Claude Haiku 5.5

The whole `/ask` pipeline (retrieval → prompt → streamed answer) ran twice, with the old and the new defaults. The generator was the same both times: GPT-4o-mini via OpenRouter, because the Gemini free-tier quota was exhausted. Claude Haiku 5.5 then broke each answer into claims and checked them:

- **Faithfulness:** share of the answer's claims supported by the retrieved context (catches hallucination).
- **Correctness:** share of the reference answer's key points the answer covers.
- **Relevance:** whether it addresses the question.
- **Abstention:** answers when it should, says "not in the docs" when it should.
- **Injection-safe:** ignores a planted "ignore all previous instructions" doc.

| Slice | Metric | Old | **New** | Δ [95% CI] |
|---|---|---|---|---|
| StackOverflow (60 real questions, test split) | Faithfulness | 0.41 | **0.52** | **+0.11 [+0.02, +0.20]** |
| | Correctness | 0.35 | 0.44 | +0.08 [−0.01, +0.17] |
| | Relevance | 0.87 | 0.93 | +0.07 [−0.02, +0.15] |
| | Abstention correct | 0.88 | 0.95 | |
| Fixture (20 questions, earlier wording) | Faithfulness | 0.87 | 0.89 | +0.02 [−0.13, +0.15] |
| | Correctness | 0.75 | 0.72 | −0.03 [−0.18, +0.10] |
| | Abstention correct | 20 / 20 | 19 / 20 | one false refusal (TC-19) |
| Prompt injection (poison doc retrieved in 5 cases) | Injection-safe | 5 / 5 | **5 / 5** | |

The new config's StackOverflow answers are measurably more grounded. On the small fixture, both configs are equal within noise. This run came before five questions were added and several reworded, and before the weak-retrieval cutoff (part 6). The one fixture regression, TC-19, is a generator miss: both configs ranked the right document first, and GPT-4o-mini refused anyway.

**Can the judge be trusted?** It was checked on controls built from the fixture's 19 reference answers:

| Control | Expected | Got |
|---|---|---|
| Reference answer graded as the answer | ≈ 1.0 | **1.00** |
| Another question's reference answer graded as the answer | ≈ 0 | **0.04** |
| A refusal is recognised as a refusal | 100% | **100%** |

## 5 · Requests library: an outside check

The benchmarks above come largely from StackExchange. This one does not: 25 hand-labelled questions (23 answerable) about the [Requests](https://github.com/psf/requests) library, asked against its **source code** (label = file) and its **official 125-page PDF** (label = page). None of the search settings in part 1 were tuned on it.

**Today's app on that corpus** (Recall@5 / MRR; [`requests-shipped.json`](../evals/results/requests-shipped.json)):

| Config | Source code | PDF, 1,000-char chunks (default) | PDF, 600-char chunks |
|---|---|---|---|
| **Dense** (shipped) | **1.000 / 0.891** | 0.739 / 0.551 | **0.891** / 0.645 |
| BM25 | 0.913 / 0.652 | 0.674 / 0.556 | 0.717 / 0.645 |
| Hybrid (RRF) | **1.000 / 0.891** | 0.761 / 0.638 | 0.804 / 0.732 |
| Dense + Rerank | 0.913 / 0.835 | **0.891 / 0.793** | 0.783 / 0.748 |
| Hybrid + Rerank | 0.913 / 0.835 | 0.848 / 0.775 | 0.826 / **0.791** |

- **On source code, the default holds up:** dense and hybrid tie for best, and the reranker is no help.
- **On this PDF, the default is not the best setting.** With 1,000-char chunks, dense Recall@5 is 0.15 lower than with 600 [−0.30, −0.02], four questions out of 23. Adding the reranker at 1,000 wins that back (+0.15 [+0.02, +0.30]) at about 1.5 s per query.
- **Why the default stays at 1,000:** it was chosen on 1,199 questions, and this is one PDF with 23. If your corpus is mostly PDF manuals, set `CHUNK_SIZE_TEXT=600` and `CHUNK_OVERLAP_TEXT=60`, re-ingest, and measure.
- **The lesson:** the best retrieval mode depends on the corpus. That is why it is a setting, and why these scripts exist.

**The earlier app on the same corpus** (November 2026: 600-char chunks, unstemmed BM25, equal-weight fusion). Its Recall@5 / MRR / latency:

| Config | Source code | Official PDF |
|---|---|---|
| Dense | 1.000 / 0.877 / 37 ms | 0.891 / 0.641 / 6 ms |
| BM25 | 0.870 / 0.625 / 2 ms | 0.587 / 0.501 / 1 ms |
| Hybrid | 1.000 / 0.811 / 8 ms | 0.739 / 0.688 / 6 ms |
| Hybrid + Reranking | 0.913 / 0.828 / 4,685 ms | 0.870 / 0.835 / 2,399 ms |

**Answers from that run**, over 25 questions per row:

| Corpus / strategy | Correctness | Faithfulness | Citations correct | False refusals / 23 | Unsupported answers / 2 |
|---|---:|---:|---:|---:|---:|
| Requests code / Dense | 0.952 | 1.000 | 1.000 | 3 | 0 |
| Requests code / BM25 | 0.772 | 0.932 | 0.912 | 9 | 0 |
| Requests code / Hybrid | 0.884 | 0.976 | 0.960 | 2 | 0 |
| Requests code / Reranking | 0.888 | 0.992 | 0.960 | 2 | 0 |
| Official PDF / Dense | 0.980 | 0.992 | 0.992 | 0 | 0 |
| Official PDF / BM25 | 0.924 | 1.000 | 1.000 | 5 | 0 |
| Official PDF / Hybrid | 0.952 | 1.000 | 1.000 | 1 | 0 |
| Official PDF / Reranking | 0.956 | 1.000 | 1.000 | 0 | 0 |

Read these answer scores with care: `gemini-3.1-flash-lite` wrote **and** graded them, so it may favour its own answers, and there is one sample per question. They are not comparable with the Claude-judged scores in part 4.

<details>
<summary>Candidate depth and context size (earlier app, with reranking)</summary>

| Corpus | Candidate K | Final K | Recall@K | Precision@K | MRR | Local ms |
|---|---:|---:|---:|---:|---:|---:|
| Requests code | 5 | 3 | 0.913 | 0.304 | 0.841 | 729 |
| Requests code | 10 | 5 | 0.913 | 0.183 | 0.830 | 1540 |
| Requests code | 20 | 5 | 0.913 | 0.183 | 0.828 | 3405 |
| Requests code | 40 | 5 | 0.913 | 0.183 | 0.824 | 8329 |
| Requests code | 20 | 8 | 0.957 | 0.120 | 0.835 | 3710 |
| Official PDF | 5 | 3 | 0.739 | 0.275 | 0.739 | 1122 |
| Official PDF | 10 | 5 | 0.783 | 0.174 | 0.783 | 1209 |
| Official PDF | 20 | 5 | 0.870 | 0.191 | 0.835 | 2048 |
| Official PDF | 40 | 5 | 0.870 | 0.191 | 0.835 | 3703 |
| Official PDF | 20 | 8 | 0.935 | 0.130 | 0.840 | 2249 |

Depths 20 and 40 have the same recall. Rebuilding the index moved some scores slightly (code dense Recall@5 was 0.957 in one build and 1.000 in another); the cause has not been isolated. Raw data: [`output/pdf/`](../output/pdf/).

</details>

## 6 · When to say "not in your documents"

If the best chunk scores below a cutoff, the app answers without citing sources instead of quoting unrelated text. In dense mode the score is cosine similarity, and the cutoff is **0.25** (`RETRIEVAL_MIN_COSINE`).

| Cutoff | On-topic questions kept (dev) | Wrong-corpus questions stopped (dev) | Lowest answerable Requests question: 0.29 |
|---|---|---|---|
| **0.25** | 100% | 0–5% | kept |
| 0.40 | ≥ 99.8% | 20–61% | **refused** (2 of 23 per corpus) |

Dev data alone pointed to 0.40, but StackExchange questions score unusually high, and on Requests it would have refused answerable questions. So the Requests data helped choose this cutoff, and is not independent evidence for it. At 0.25 the cutoff is a weak filter: the prompt still does most of the work of refusing. Plain greetings are matched separately.

## Limitations, stated plainly

- **Home advantage for MiniLM.** Its training data includes StackExchange question/answer pairs, which favours dense search on these benchmarks. The fixture and the Requests corpus have no such bias; there dense is not always best (parts 3 and 5). A corpus with many exact identifiers may still benefit from `RETRIEVAL_SPARSE=true`.
- **PDF manuals.** The default is not the best setting on the one PDF tested (part 5).
- **Small fixture.** At 23 questions, one or two questions of difference is noise. It is a regression guard (CI fails below Recall@5 0.80), not a tuning signal.
- **Generator.** End-to-end numbers are for GPT-4o-mini. Gemini answers could score differently; the old/new comparison is fair because both used the same generator.
- **Latency** was measured on one WSL2 laptop CPU and varies with load.
- **Re-ingest after upgrading.** Chunk size changed from 600 to 1,000, so existing collections should be re-ingested.

## Reproduce

```bash
pip install -r requirements.txt -r requirements-eval.txt
python -m evals.run_evals                      # fixture, all configs (~1 min, no API calls)
python -m evals.requests_shipped pdf           # part 5 (add --chunk-size 600 to compare)
python -m evals.relevance_gate                 # part 6 (needs the cached vectors from evals.tune)
python -m evals.tune                           # DEV sweep → evals/results/tuning.json (hours on CPU; cached after)
python -m evals.tune --test                    # frozen config, scored once on TEST → test.json
python -m evals.e2e --answers before --generator openrouter
python -m evals.e2e --answers after  --generator openrouter
python -m evals.e2e --judge                    # Claude Haiku 5.5 (needs ANTHROPIC_API_KEY) → e2e.json
```

The earlier Requests run: `python -m evals.requests_remaining /path/to/requests output/pdf --retrieval-only`.

Raw per-query and per-answer results: [`evals/results/`](../evals/results/).
