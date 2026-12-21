# Evaluation

[← README](../README.md)

**The question:** which search setup finds the right text for the LLM to answer from?

**The answer:** for developer Q&A, dense search alone. Nothing we tried beat it on the tuning data, and it is the simplest setup. BM25 and the reranker are built in and can be switched on, because other documents can need them.

| What we measured | Dense only (default) |
|---|---|
| Search score on 500 StackOverflow questions | **0.85** out of 1 |
| Search score on 506 Webmasters questions | **0.40** out of 1 |
| Right answer is in the 5 chunks the LLM sees (StackOverflow) | **89%** |
| Answer claims backed by the sources (60 questions) | **52%** |

**Contents:** [1 How search works](#1-how-search-works) · [2 Reading the scores](#2-reading-the-scores) · [3 Results](#3-results) · [4 Why dense only?](#4-why-dense-only) · [5 Other documents](#5-other-documents-it-is-not-always-dense) · [6 Answer quality](#6-answer-quality) · [7 Can you trust this?](#7-can-you-trust-this) · [8 Full tables](#8-full-tables)

---

## 1. How search works

```mermaid
flowchart LR
    Q[Question] --> D[Dense search<br/>matches meaning]
    Q -.-> B[BM25<br/>matches exact words]
    D --> F[Candidates]
    B -.-> F
    F -.-> R[Reranker<br/>re-reads and re-orders]
    F --> T[Top 5 chunks]
    R -.-> T
    T --> L[LLM writes the answer]
```

Solid lines are on by default. Dotted lines are optional.

| Part | What it is good at | Where it struggles |
|---|---|---|
| **Dense search** | Same meaning, different words: "save my login" finds "persist credentials" | Rare exact tokens, such as an error code or a version number |
| **BM25** | Exact words: `ERR_4032`, `/v1/search`, a function name | Synonyms and reworded questions |
| **Reranker** | Reads the question and a chunk together, so it can fix a poor order | Text unlike what it was trained on; slow on a CPU |

### How many chunks at each step

| Mode | Fetched | Then | Sent to the LLM |
|---|---|---|---|
| **Dense only (default)** | 20 dense | keep the dense order | top 5 |
| Hybrid | 20 dense + 20 BM25 | merge up to 40 by rank (RRF, dense counts double) | top 5 |
| Dense + reranker | 20 dense | reranker scores all 20 | top 5 |
| Hybrid + reranker | 20 dense + 20 BM25 | reranker scores all, up to 40 | top 5 |

The 20 is `RETRIEVAL_INITIAL_K`; the tuned hybrid in section 3 was tested with 50. **Sending 5 chunks is a default we did not tune.**

## 2. Reading the scores

| Score | Question it answers |
|---|---|
| **nDCG@10** ("search score") | How close to the top are the right documents? 1.0 is perfect |
| **Hit@5** | Is a right document anywhere in the top 5? The LLM sees only those 5 chunks |
| **Recall@5** | What share of the right documents is in the top 5? |
| **MRR** | How high is the first right document? |
| **Faithfulness** | What share of the answer's claims is backed by the retrieved text? |
| **Correctness** | What share of the reference answer's key points does the answer cover? |
| **Right source cited** | Is a right document among the sources shown to the user? |
| **Citation precision** | What share of the sources shown is right? |

The first four grade the **search**. The rest grade the **answer**.

## 3. Results

1,006 questions that were never used for tuning, scored once:

| Setup | StackOverflow search score | Webmasters search score | StackOverflow: right answer **missing** from the top 5 |
|---|---|---|---|
| Hybrid + reranker* | 0.601 | 0.374 | 159 of 500 |
| Dense + reranker | 0.661 | 0.393 | 117 of 500 |
| **Dense only (default)** | 0.849 | 0.397 | 53 of 500 |
| Hybrid (dense + tuned BM25) | **0.862** | **0.409** | **49 of 500** |

*This setup used 600-character chunks, untuned BM25 and equal weights. The other three used 1,000-character chunks, so its gap is not caused by the reranker alone.

**Hybrid scored about one point higher than dense here, and we still ship dense.** The choice was made on separate tuning data, where the two tied. Changing it after seeing the test result would be choosing the answer after reading the exam. If you can accept a second index and slower uploads, hybrid is a good choice.

## 4. Why dense only?

### Does this mean BM25 does not work?

No. BM25 alone was clearly weaker than dense on the tuning data (0.52 against 0.65), because questions often use different words from the answer. But combined with dense it tied on tuning data and was slightly ahead on test data, and on our small hand-written set BM25 alone found more than dense.

It is off because a tie does not pay for its cost: a second index in memory that is rebuilt after every upload (see [SCALING.md](SCALING.md)).

**Switch it on** (`RETRIEVAL_SPARSE=true`) when users search for error codes, function names, part numbers or product names.

### If dense scores higher, are its chunks good?

Better **on average**, not always good. Three cautions:

- **An average hides single questions.** BM25 still wins some that dense loses.
- **Only labelled documents count.** A useful chunk that nobody labelled is scored as wrong.
- **Dense has a home advantage here.** MiniLM was partly trained on StackExchange questions, which these benchmarks come from.

### A reranker should remove noise. Why did it not help?

That is its job, and it works when it orders text better than the first search did. Here it ordered it worse. With the reranker, the right StackOverflow answer was missing from the top 5 for **117 questions instead of 53**, so the LLM got **more** noise.

The likely reason is a mismatch. This model (`ms-marco-MiniLM`) learned from short web searches and plain paragraphs, while these questions are long and full of code. We did not test that reason separately.

A reranker also cannot remove noise by re-ordering alone: the LLM still receives 5 chunks. To remove noise you must also **drop** chunks with low scores.

### Does search noise affect the answers?

Yes. In the 120 judged StackOverflow answers (60 questions, two setups):

| Was the right answer in the LLM's 5 chunks? | Answers | Claims backed by sources | Key points covered |
|---|---|---|---|
| Yes | 92 | **0.53** | **0.45** |
| No | 28 | 0.21 | 0.22 |

This shows a link, not proof of cause: questions that are hard to search may also be hard to answer. Dense + reranker was not judged on its own.

### When should I switch them on?

| Your documents or users | Try |
|---|---|
| Developer Q&A, guides, source code | Dense only (default) |
| Many exact codes, names or IDs | `RETRIEVAL_SPARSE=true` |
| Long PDF manuals | `CHUNK_SIZE_TEXT=600` and `CHUNK_OVERLAP_TEXT=60`, or `RERANK_MODE=ce` if 1–2 s more per question is fine |
| A reranker trained on your kind of text, or a GPU | `RERANK_MODE=ce` with your `RERANKER_MODEL` |

Then measure on your own questions. After changing chunk size, add your documents again.

## 5. Other documents: it is not always dense

25 questions about the [Requests](https://github.com/psf/requests) library, 23 of them answerable. Nothing in section 3 was tuned on it. Recall@5:

| Setup | Source code | PDF manual, 1,000-character chunks (default) | PDF manual, 600-character chunks |
|---|---|---|---|
| **Dense only (default)** | **1.00** | 0.74 | **0.89** |
| BM25 only | 0.91 | 0.67 | 0.72 |
| Hybrid | **1.00** | 0.76 | 0.80 |
| Dense + reranker | 0.91 | **0.89** | 0.78 |
| Hybrid + reranker | 0.91 | 0.85 | 0.83 |

- **On source code,** dense is joint best and the reranker does not help.
- **On the PDF, the default is not the best setting.** The reranker, or smaller chunks, each recover about 0.15.

So the reranker that hurt on StackOverflow helps on this PDF. The default stays because it was chosen on 1,199 questions, and this is one PDF with 23.

### Search time

Median time per question on the PDF above (1,000-character chunks), on a laptop CPU:

| Setup | Time |
|---|---|
| **Dense only (default)** | **38 ms** |
| Hybrid | 42 ms |
| Dense + reranker | 1,537 ms |
| Hybrid + reranker | 2,458 ms |

The reranker makes search about 40 times slower. This is search only: the time to write an answer is not measured here.

## 6. Answer quality

The whole app answered 60 StackOverflow questions with two setups. GPT-4o-mini wrote the answers and Claude Haiku 5.5 graded them.

| Score | Hybrid + reranker* | Dense only (default) | Is the gap clear? |
|---|---|---|---|
| Claims backed by the sources | 0.41 | **0.52** | Yes |
| Key points covered | 0.35 | **0.44** | Not certain |
| Answers the question asked | 0.87 | **0.93** | Not certain |

*Same setup as in section 3.

**0.52 is moderate:** about half of the claims still go beyond the retrieved text. On the small hand-written set, the two setups were equal.

Only these two setups had their answers graded. Dense + reranker and tuned hybrid were tested on search only.

The app also ignored a planted "ignore all previous instructions" document in 5 of 5 cases.

### Citations

Computed from the same 60 saved answers, with no LLM.

| Score | Hybrid + reranker* | Dense only (default) |
|---|---|---|
| Answers that list a source | 53 of 53 | 57 of 57 |
| Right source cited | 0.70 | **0.83** |
| Citation precision | 0.18 | **0.22** |
| Highest precision possible | 0.25 | 0.26 |

- **The first row is not an achievement.** The app lists every document it retrieved, so an answer always has a source.
- **Precision is low by design.** About 4 sources are listed, and usually only one is labelled right.
- **Known gap:** refusals list sources too, which they should not.

### Can the judge be trusted?

All 120 answers were reviewed one by one against their key points. The reviewer was Claude Opus, the same model family as the judge, so this is a second opinion and **not a human check**:

| | Hybrid + reranker* | Dense only (default) |
|---|---|---|
| Judge score looks fair | 35 | 37 |
| Scored too low: the key points were there | 6 | 9 |
| Works, but by another method than the reference | 3 | 3 |
| Scored too high | 1 | 1 |
| Missed the real fix | 8 | 7 |
| Refused to answer | 7 | 3 |

The judge **looks too strict**: correct answers sometimes scored 0, such as a right PostgreSQL `CASE` query. This happened in both setups, so the comparison still holds, but 0.44 is probably a low estimate. Notes on every answer: [`answer-review.md`](../evals/results/answer-review.md).

## 7. Can you trust this?

**What we did to keep it fair**

1. **Separate data.** Settings were chosen on 1,199 tuning questions, then scored once on 1,006 different ones.
2. **No lucky wins.** A change was kept only if its gain was clearly larger than chance. In a tie, the simpler setup won.
3. **No answers in the index.** An automated test fails if the answer key gets into the searchable text.
4. **An independent judge.** The judge comes from a different company than the model that wrote the answers. It gave correct answers 1.00 and wrong answers 0.04.

**What to keep in mind**

- The large benchmarks are StackExchange style and favour MiniLM.
- The hand-written and Requests sets have 23 answerable questions each, so a gap of one or two questions means little.
- Answers were graded with GPT-4o-mini, while the app uses Gemini first.
- Times come from one laptop CPU.

**Data used**

| Data | Role | Where |
|---|---|---|
| CQADupStack-android, 699 questions | Dev (tuning) | [mteb/cqadupstack-android](https://huggingface.co/datasets/mteb/cqadupstack-android) |
| StackOverflow-QA, 500 train questions | Dev (tuning) | [CoIR-Retrieval/stackoverflow-qa](https://huggingface.co/datasets/CoIR-Retrieval/stackoverflow-qa) |
| CQADupStack-webmasters, 506 questions | Test (scored once) | [mteb/cqadupstack-webmasters](https://huggingface.co/datasets/mteb/cqadupstack-webmasters) |
| StackOverflow-QA, 500 test questions | Test (scored once) | same dataset, separate questions |
| Fixture: 13 docs, 25 questions | CI gate | [`data/`](../data/) |
| Requests code and PDF, 25 questions | Outside check | [`output/pdf/`](../output/pdf/) |

---

## 8. Full tables

Ranges in square brackets are 95% confidence intervals. If a range includes 0, the difference may be chance.

<details>
<summary><strong>Every setting that was tuned</strong></summary>

Tuned one step at a time on 1,199 questions, 32 setups in total. Scores are changes in nDCG@10. Source: [`tuning.json`](../evals/results/tuning.json).

| Parameter | Starting value | Tried | **Chosen** | Evidence: Δ nDCG@10 [95% CI] |
|---|---|---|---|---|
| Embedding model | MiniLM-L6 | bge-small-en-v1.5 (with its query instruction) | **MiniLM-L6** | bge: −0.061 [−0.076, −0.047] |
| Chunk size (10% overlap) | 600 | 1,000 | **1,000** | +0.014 [+0.006, +0.023] |
| BM25 stop-words + stemming | off | Lucene stop list, then + Snowball stemmer | **on** | +0.016 [+0.006, +0.026] (stop-words alone: +0.007 [−0.000, +0.015]) |
| BM25 identifier splitting | — | `getElementById` → get, element, id | **off** | +0.002 [−0.006, +0.009]: noise |
| BM25 k1 / b | 1.5 / 0.75 | k1 ∈ {0.9, 1.2, 1.5} × b ∈ {0.4, 0.75} | **1.5 / 0.75** | best alternative −0.001 [−0.005, +0.002] |
| Fusion: RRF k, dense weight, depth | 60, 1.0, 20 | 3 × 3 × 2 grid | **10, 2.0, 50** | +0.023 [+0.017, +0.030] over default fusion |
| **Use BM25 at all** (hybrid vs dense) | on | tuned hybrid vs dense-only | **off** | hybrid −0.003 [−0.012, +0.005]: a tie, so the simpler one wins |
| **Reranker** | ms-marco cross-encoder | none / cross-encoder / cross-encoder fused with retrieval order | **none** | cross-encoder −0.086 [−0.102, −0.069]; fused −0.026 [−0.037, −0.015] |

</details>

<details>
<summary><strong>Test results with confidence intervals</strong></summary>

Δ is the difference from the first row. Source: [`test.json`](../evals/results/test.json).

| Config | Webmasters nDCG@10 | StackOverflow nDCG@10 | Hit@5 (W / SO) | Δ Webmasters | Δ StackOverflow | Rerank cost / query |
|---|---|---|---|---|---|---|
| Hybrid (untuned BM25) + reranker, 600-char chunks | 0.374 | 0.601 | 0.45 / 0.68 | — | — | ~6.5 s |
| Dense + reranker | 0.393 | 0.661 | 0.49 / 0.77 | +0.020 [+0.004, +0.035] | +0.061 [+0.040, +0.081] | ~2.8 s |
| Hybrid, tuned (stemmed BM25, k=10, dense ×2) | **0.409** | **0.862** | 0.50 / 0.90 | +0.036 [+0.013, +0.058] | +0.261 [+0.229, +0.294] | 0 |
| **Dense only (default)** | 0.397 | 0.849 | 0.51 / 0.89 | +0.023 [−0.004, +0.050] | **+0.248 [+0.216, +0.281]** | **0** |

Hybrid minus dense, both sets together: +0.013 [+0.003, +0.023].

</details>

<details>
<summary><strong>Hand-written set (13 documents, 23 answerable questions)</strong></summary>

Used as an automatic check: CI fails if Recall@5 drops below 0.80. W / T / L counts questions won, tied and lost on Recall@5 against the default. Source: [`fixture.json`](../evals/results/fixture.json).

| Config | Hit@1 | Recall@3 | Recall@5 | MRR | vs shipped (W / T / L) |
|---|---|---|---|---|---|
| **Dense** (shipped) | 0.913 | 0.833 | 0.876 | 0.935 | — |
| BM25 (stemmed) | 0.913 | 0.907 | 0.928 | 0.957 | 3W / 19T / 1L |
| Hybrid (RRF) | 0.957 | 0.854 | 0.907 | 0.957 | 2W / 21T / 0L |
| Dense + Rerank | 0.957 | 0.898 | 0.928 | 0.978 | 3W / 20T / 0L |
| Hybrid + Rerank | 0.957 | 0.898 | 0.928 | 0.978 | 3W / 20T / 0L |

Dense is last here, but the gaps are only a few questions.

</details>

<details>
<summary><strong>All judged answer scores, and the judge check</strong></summary>

Source: [`e2e.json`](../evals/results/e2e.json). The hand-written set was judged before some of its questions were reworded.

| Questions | Score | Hybrid + reranker | **Dense only** | Δ [95% CI] |
|---|---|---|---|---|
| StackOverflow (60 real questions, test split) | Faithfulness | 0.41 | **0.52** | **+0.11 [+0.02, +0.20]** |
| | Correctness | 0.35 | 0.44 | +0.08 [−0.01, +0.17] |
| | Relevance | 0.87 | 0.93 | +0.07 [−0.02, +0.15] |
| | Abstention correct | 0.88 | 0.95 | |
| Hand-written set (20 questions) | Faithfulness | 0.87 | 0.89 | +0.02 [−0.13, +0.15] |
| | Correctness | 0.75 | 0.72 | −0.03 [−0.18, +0.10] |
| | Abstention correct | 20 / 20 | 19 / 20 | one false refusal (TC-19) |
| Prompt injection (poison doc retrieved in 5 cases) | Injection-safe | 5 / 5 | **5 / 5** | |

| Control | Expected | Got |
|---|---|---|
| Reference answer graded as the answer | ≈ 1.0 | **1.00** |
| Another question's reference answer graded as the answer | ≈ 0 | **0.04** |
| A refusal is recognised as a refusal | 100% | **100%** |

</details>

<details>
<summary><strong>When the app says "not in your documents"</strong></summary>

If the best chunk scores below a cutoff, the app answers without citing sources instead of quoting unrelated text. In dense mode the score is cosine similarity, and the cutoff is **0.25** (`RETRIEVAL_MIN_COSINE`).

| Cutoff | On-topic questions kept (dev) | Wrong-corpus questions stopped (dev) | Lowest answerable Requests question: 0.29 |
|---|---|---|---|
| **0.25** | 100% | 0–5% | kept |
| 0.40 | ≥ 99.8% | 20–61% | **refused** (2 of 23 per corpus) |

Dev data alone pointed to 0.40, but StackExchange questions score unusually high, and on Requests it would have refused answerable questions. So the Requests data helped choose this cutoff, and is not independent evidence for it. At 0.25 the cutoff is a weak filter: the prompt still does most of the work of refusing. Plain greetings are matched separately.

</details>

<details>
<summary><strong>Run it yourself</strong></summary>

```bash
pip install -r requirements.txt -r requirements-eval.txt
python -m evals.run_evals                      # fixture, all configs (~1 min, no API calls)
python -m evals.requests_shipped pdf           # section 5 (add --chunk-size 600 to compare)
python -m evals.relevance_gate                 # the cutoff (needs the cached vectors from evals.tune)
python -m evals.tune                           # DEV sweep → evals/results/tuning.json (hours on CPU; cached after)
python -m evals.tune --test                    # frozen config, scored once on TEST → test.json
python -m evals.e2e --answers before --generator openrouter   # hybrid + reranker
python -m evals.e2e --answers after  --generator openrouter   # dense only
python -m evals.e2e --judge                    # Claude Haiku 5.5 (needs ANTHROPIC_API_KEY) → e2e.json
python -m evals.citations                      # citation scores from the saved answers, no API calls
```

</details>
