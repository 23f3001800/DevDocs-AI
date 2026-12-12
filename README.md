# DevDocs AI

**RAG over any GitHub repo or docs site — instant, grounded answers from your codebase, no sign-up required.**

[![CI/CD](https://github.com/23f3001800/DevDocs-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/23f3001800/DevDocs-AI/actions)
[![Docker](https://img.shields.io/badge/docker-ready-blue?logo=docker)](Dockerfile)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue?logo=python)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## The Problem

Developers waste **hours** searching through docs, README files, and source code to find answers. Existing search tools return keyword matches — not answers. LLMs hallucinate when they don't have your specific docs.

**DevDocs AI** solves this by combining:
- **Benchmark-tuned retrieval**: every setting chosen on dev data and confirmed on held-out test sets; dense search won, with BM25 fusion and reranking kept as tested switches (see [Evaluation](#evaluation))
- **Gemini** for grounded, citation-backed answers, with **OpenRouter** as an automatic fallback
- **SSE streaming** for instant time-to-first-token

---

## Architecture Overview

<p align="center">
  <img src="assets/pipeline-flow.svg" width="100%" alt="DevDocs AI system architecture" />
</p>

## How It Works — Anonymous Per-Session

There is **no login, no account, no roles**. The server issues an opaque, signed `HttpOnly`, `SameSite=Lax` session cookie. The browser sends it automatically; client-supplied owner identifiers are ignored, so changing a header cannot impersonate another session.
The verified session is the owner of everything:

- **Private knowledge base** — chunks you ingest are visible only to your session.
- **Private chat history** — conversations and messages are scoped to your session.
- **Free daily limit** — each session gets `FREE_DAILY_LIMIT` (default **5**) free questions per UTC day on the server's Gemini key.
- **BYOK to continue** — send your own Gemini key as `X-Api-Key` and the daily limit no longer applies (your key, your quota).

**LLM order in production: Gemini → OpenRouter.** Gemini (`gemini-2.5-flash`) answers first. If it fails before the first token (quota, outage), OpenRouter (`gpt-4o-mini`) answers instead. A stream that has already started is never restarted on another provider. No Anthropic model runs in production: Claude Haiku is only the offline evaluation judge, it is not in the runtime image, and a test enforces this. Without a Gemini key the app uses a mock provider for local/offline work, and refuses to boot in production.

---

## Key Features

| Feature | Implementation |
|---------|---------------|
| 🔍 **Tuned Retrieval** | MiniLM dense search over 1,000-char chunks, chosen from 32 benchmarked configs |
| 🧪 **Optional Hybrid + Rerank** | Tuned BM25 (stemming, weighted RRF) and a cross-encoder, one setting away; off by default because they did not beat dense |
| ⚡ **Streaming Answers** | Server-Sent Events, real-time token delivery (measure TTFT with `python -m evals.run_evals --ttft 3`) |
| 🧑‍💻 **Anonymous sessions** | Signed HttpOnly cookie scopes a private KB + chat history — no account required |
| 🔑 **BYOK** | Bring your own Gemini key to answer past the free daily limit |
| 🐳 **Production Docker** | Multi-stage, non-root, HEALTHCHECK, CPU-only torch, models baked in |
| 📈 **Observability** | Optional LangSmith tracing + embedding cache metrics |
| 🚀 **Zero Cold Start** | Models baked into the image + pre-warmed on startup |

---

## Evaluation

**Result in one line:** every retrieval setting was tuned on development benchmarks, then the winner was scored once on held-out test sets. The best config is **dense search alone** (MiniLM, 1,000-char chunks). BM25 fusion tied it on dev (and edged it by about one point on test), and the cross-encoder reranker made results worse while costing seconds per query. On held-out StackOverflow questions, nDCG@10 rose from 0.60 to 0.85. Both are kept as switches (`RETRIEVAL_SPARSE`, `RERANK_MODE`), off by default.

### The rules that keep it honest

| Risk | Guard |
|---|---|
| Tuning on the test set | Tune on **DEV**, report once on **TEST**. DEV = CQADupStack-android (699 queries) + 500 StackOverflow-QA *train* queries. TEST = CQADupStack-webmasters (506 queries) + 500 StackOverflow-QA *test* queries (disjoint from train). |
| Calling noise a win | A change is adopted only if the paired-bootstrap **95% CI** of its nDCG@10 gain is entirely above 0. A tie keeps the simpler option. |
| Answer key in the index | The in-repo fixture PDF also holds its answer key. `scripts/build_eval_corpus.py` extracts only the 13 docs, and `tests/test_eval_integrity.py` fails CI if a question, answer or doc ID leaks into the corpus. (An earlier fixture table was inflated by exactly this leak; it has been withdrawn.) |
| Text-matching relevance | A hit is decided by each chunk's `doc_id` **metadata**, never by substrings. |
| A judge grading its own model | Answers come from GPT-4o-mini; the judge is **Claude Haiku 5.5**, a different model family. Its scores are checked against controls (below). |

nDCG@10 measures how high the right documents rank in the top 10 (1.0 = perfect). Hit@5 is the share of questions with a right document in the top 5.

### 1 · Every parameter, and why it has its value (DEV, 1,199 queries)

Settings were tuned one stage at a time (32 distinct configs in total), each stage starting from the previous winner. Full grid: [`evals/results/tuning.json`](evals/results/tuning.json).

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

### 2 · Held-out TEST, scored once (1,006 queries)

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

Cost figures are cross-encoder time per query, measured on this laptop CPU. The old default reranks the union of 20 dense + 20 BM25 candidates (up to 600 chars each); dense + reranker reranks 20 candidates of up to 1,000 chars. Per-query results: [`evals/results/test.json`](evals/results/test.json).

### 3 · In-repo fixture: 13 docs, 19 answerable questions

Hand-written docs, run through the real retriever in an isolated index. It has no StackExchange bias, but it is small.

| Config | Hit@1 | Recall@3 | Recall@5 | MRR | vs shipped (W / T / L) | p50 ms |
|---|---|---|---|---|---|---|
| **Dense** (shipped) | 0.842 | 0.824 | 0.850 | 0.895 | — | 32 |
| BM25 (stemmed) | 0.895 | 0.861 | 0.887 | 0.939 | 3W / 15T / 1L | <1 |
| Hybrid (RRF) | 0.842 | 0.850 | 0.887 | 0.895 | 2W / 17T / 0L | 29 |
| Dense + Rerank | 0.947 | 0.824 | 0.861 | 0.947 | 2W / 16T / 1L | 598 |
| Hybrid + Rerank | 0.947 | 0.824 | 0.861 | 0.947 | 2W / 16T / 1L | 918 |

W / T / L counts per-question wins, ties and losses on Recall@5 against the shipped config. Every alternative differs from dense by at most 3 of 19 questions, so none of these differences is significant. Here the reranker does help put the right doc first (Hit@1 0.84 → 0.95, two questions), the opposite of the benchmarks. That fits the idea that the reranker suits short web-style prose rather than developer Q&A. The fixture is the CI regression gate (fails below Recall@5 0.80), not a tuning signal. Latency counts the query embedding for every config.

### 4 · End-to-end answers, judged by Claude Haiku 5.5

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
| Fixture (20 questions) | Faithfulness | 0.87 | 0.89 | +0.02 [−0.13, +0.15] |
| | Correctness | 0.75 | 0.72 | −0.03 [−0.18, +0.10] |
| | Abstention correct | 20 / 20 | 19 / 20 | one false refusal (TC-19) |
| Prompt injection (poison doc retrieved in 5 cases) | Injection-safe | 5 / 5 | **5 / 5** | |

The new config's StackOverflow answers are measurably more grounded. On the small fixture, both configs are equal within noise. The one fixture regression, TC-19, is a generator miss: both configs ranked the right document first, and GPT-4o-mini refused anyway.

**Can the judge be trusted?** It was checked on controls built from the fixture's 19 reference answers:

| Control | Expected | Got |
|---|---|---|
| Reference answer graded as the answer | ≈ 1.0 | **1.00** |
| Another question's reference answer graded as the answer | ≈ 0 | **0.04** |
| A refusal is recognised as a refusal | 100% | **100%** |

### Limitations, stated plainly

- **Home advantage for MiniLM.** Its training data includes StackExchange question/answer pairs, which favours dense search on these benchmarks. The fixture (hand-written docs) has no such bias, and there BM25 did best (3 wins, 1 loss over 19 questions; not significant). A corpus with many exact identifiers may still benefit from `RETRIEVAL_SPARSE=true`.
- **Small fixture.** At 19 questions, one or two questions of difference is noise. It is a regression guard (CI fails below Recall@5 0.80), not a tuning signal.
- **Generator.** End-to-end numbers are for GPT-4o-mini. Gemini answers could score differently; the old/new comparison is fair because both used the same generator.
- **Latency** was measured on one WSL2 laptop CPU and varies with load.
- **Re-ingest after upgrading.** Chunk size changed from 600 to 1,000, so existing collections should be re-ingested.

### Reproduce

```bash
pip install -r requirements.txt -r requirements-eval.txt
python -m evals.run_evals                      # fixture, all configs (~1 min, no API calls)
python -m evals.tune                           # DEV sweep → evals/results/tuning.json (hours on CPU; cached after)
python -m evals.tune --test                    # frozen config, scored once on TEST → test.json
python -m evals.e2e --answers before --generator openrouter
python -m evals.e2e --answers after  --generator openrouter
python -m evals.e2e --judge                    # Claude Haiku 5.5 (needs ANTHROPIC_API_KEY) → e2e.json
```

Raw per-query and per-answer results: [`evals/results/`](evals/results/).


---

## Architecture

<p align="center">
  <img src="assets/pipeline-flow.svg" width="100%" alt="Animated DevDocs AI ingestion and query pipeline" />
</p>

<details>
<summary><strong>1 · Ingest documentation</strong></summary>

Repositories, documentation sites, and PDFs are loaded, split with language-aware chunking, embedded with MiniLM, and stored in a private ChromaDB collection.

</details>

<details>
<summary><strong>2 · Retrieve</strong></summary>

Each question is embedded with MiniLM and matched against your private chunks by cosine similarity. With `RETRIEVAL_SPARSE=true`, a stemmed BM25 search runs too and weighted Reciprocal Rank Fusion merges the two rankings.

</details>

<details>
<summary><strong>3 · Generate</strong></summary>

Gemini streams a grounded answer and its source paths over Server-Sent Events. An optional cross-encoder can rerank the candidates first (`RERANK_MODE=ce`).

</details>

## Observability

DevDocs AI has two complementary observability paths:

### Built-in operational metrics

The public `GET /metrics` endpoint exposes lightweight, in-process measurements:

- Request and error counts
- Average and p95 end-to-end latency
- Average and p95 time-to-first-token (TTFT)
- LLM calls, failures, average duration, and providers used
- Embedding-cache hits, misses, hit rate, and current size
- Answers returned with source citations

These counters are process-local and reset when the application restarts. With multiple workers or replicas, each process reports only its own measurements. Use a shared monitoring system such as Prometheus before relying on them for production-wide reporting.

### Optional LangSmith tracing

LangSmith tracing is installed but disabled by default. When enabled, the synchronous and streaming RAG chains are recorded as `ask_sync` and `ask_stream` traces, making it possible to inspect execution timing and failures outside the application.

```env
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your-langsmith-api-key
LANGCHAIN_PROJECT=devdocs-ai
```

If tracing is disabled or the LangSmith package is unavailable, its decorators become no-ops and the RAG pipeline continues normally. LangSmith is therefore an optional external tracing integration—not a required runtime dependency or a complete monitoring stack.

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/23f3001800/DevDocs-AI.git
cd DevDocs-AI
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env with your key:
#   GOOGLE_API_KEY=...
```

### 3. Ingest Documentation

```bash
# Ingest a GitHub repo
python scripts/ingest.py --source https://github.com/tiangolo/fastapi

# Ingest a docs URL
python scripts/ingest.py --source https://docs.python.org/3/tutorial/
```

### 4. Run

```bash
uvicorn app.main:app --reload
# Open http://localhost:8000 for the chat UI
# API docs at http://localhost:8000/docs
```

### Docker (Recommended)

```bash
docker compose up --build
# Or standalone:
docker build -t devdocs-ai . && docker run -p 8000:8000 --env-file .env devdocs-ai
```

### Production configuration

The Docker image sets `APP_ENV=production`, which makes the app **fail-closed** —
it refuses to start unless these are set:

| Variable | Why it's required |
|----------|-------------------|
| `GOOGLE_API_KEY` | Without it the app would silently answer with the mock provider while `/health` stayed green. |
| `ALLOWED_ORIGINS` | Comma-separated CORS origins. Defaults to `*` — pin to your frontend origin. |
| `SESSION_SECRET` | At least 32 random characters in production; signs anonymous session cookies. |

Strongly recommended: `OPENROUTER_API_KEY`, the fallback when Gemini fails. Without it the app logs a warning at startup and a Gemini quota error fails the request.

`docker compose` overrides `APP_ENV` to `development` for local runs.

### Deploy for free

The app needs **~735 MB of RAM** (measured: CPU torch + MiniLM + Chroma, after warm-up, before ingesting documents). Choose a host with at least 1 GB.

| Host | Free RAM | Fits? | Notes |
|---|---|---|---|
| Hugging Face Spaces (Docker) | 16 GB, 2 vCPU | ✅ with PRO | Docker Spaces need a PRO subscription (free accounts get HTTP 402). `python scripts/deploy_hf_space.py` deploys it. |
| Google Cloud Run | set per service (1 GiB+) | ✅ | Free monthly allowance, but needs a billing account; scales to zero, so the first request after idle waits for the models to load. |
| Render (`render.yaml`) | 512 MB | ❌ on free/starter | The blueprint works as-is on the paid `standard` plan (2 GB). |
| Koyeb / Railway / Fly | ≤ 512 MB or trial credit | ❌ | |

**Render:** Dashboard → New → Blueprint → select this repo. `render.yaml` builds the Dockerfile, generates `SESSION_SECRET`, and prompts for `GOOGLE_API_KEY` and `OPENROUTER_API_KEY`. Change `plan: free` to `standard` before deploying, or the service will hit the 512 MB limit.

Free hosts have no persistent disk, so ingested docs and chat history reset when the container restarts.

---

## API Reference

The first same-origin request receives a signed session cookie; the browser sends it
automatically. Add `X-Api-Key: <your-gemini-key>` to use your own key and bypass the
free daily limit.

### Query

```bash
curl -c /tmp/devdocs-cookie.txt -b /tmp/devdocs-cookie.txt -X POST http://localhost:8000/ask \
  -H "Accept: text/event-stream" \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I create a POST endpoint in FastAPI?", "k": 5}'
```

Responses stream as **Server-Sent Events**: `token` (`{"text": "..."}`),
`sources` (`{"sources": [...]}`), then `done`. A failure mid-stream — including
hitting the free daily limit (`{"code": "limit_reached"}`) — arrives as an
`error` event, because once streaming starts the HTTP 200 is already committed.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/ask` | POST | Ask a question — streams the answer over SSE |
| `/usage` | GET | Today's free-question usage for this session |

### Ingest

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/ingest` | POST | Queue a repo/URL/PDF ingest → **202** `{job_id}` |
| `/ingest/upload` | POST | Upload a PDF and queue it → **202** `{job_id}` |
| `/ingest/{job_id}` | GET | Poll job status (submitter only) |
| `/search-sources` | POST | Web search for candidate sources to ingest |
| `/sources/mine` | GET | List the sources this session has ingested |
| `/sources` | DELETE | Delete every chunk from a source you own |

Ingestion is asynchronous because cloning + chunking + embedding a real
repository takes minutes, and load balancers cut idle connections at ~230s.
Every submitted URL passes an **SSRF guard** (private / loopback / link-local /
cloud-metadata addresses are rejected) before the server makes any network call.

### Chat history

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/conversations` | GET | List this session's conversations |
| `/conversations` | POST | Create a new (empty) conversation |
| `/conversations/{id}` | GET | Get a conversation and its messages (owner only) |
| `/conversations/{id}` | DELETE | Delete a conversation (owner only) |

### Ops (public)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/metrics` | GET | Operational metrics + cache stats |
| `/health` | GET | Health check + chunk count |

---

## Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| **LLM** | Gemini (`gemini-2.5-flash`) → OpenRouter (`gpt-4o-mini`) fallback | Fast, cheap, long context; the fallback keeps answers flowing through a Gemini quota or outage |
| **Embeddings** | all-MiniLM-L6-v2 | Beat bge-small-en-v1.5 by 0.061 nDCG@10 on dev; fast, 384-dim |
| **Vector DB** | ChromaDB | Persistent, embedded, zero-config |
| **Sparse Search** (optional) | BM25 as a SciPy sparse matrix, Snowball stemming | Exact-token matching for identifier-heavy corpora; tied dense on the benchmarks, so off by default |
| **Reranker** (optional) | CrossEncoder ms-marco | Lowered nDCG@10 on developer Q&A and costs seconds per query on CPU, so off by default |
| **Evaluation** | BEIR / CoIR benchmarks + Claude Haiku 5.5 judge | Dev/test split, bootstrap CIs, a judge from a different model family than the generator |
| **Framework** | FastAPI | Async, streaming, auto OpenAPI docs |
| **Sessions** | SQLite (per signed cookie owner) | Private KB + chat history, no accounts |
| **Tracing** | LangSmith (optional) | Full observability for LLM calls |
| **CI/CD** | GitHub Actions | lint → test → leak-free retrieval gate → Docker |
| **Deploy** | Docker: Render (`render.yaml`), Cloud Run or Hugging Face Spaces | Multi-stage, non-root, CPU-only torch (~1.5 GB saved) |

---

## Project Structure

```
DevDocs-AI/
├── app/
│   ├── main.py              # FastAPI app — routes, sessions, middleware
│   ├── chain.py             # RAG chain — retrieval → Gemini → response
│   ├── llm_providers.py     # Gemini provider + mock fallback + streaming
│   ├── hybrid_retriever.py  # Dense (+ optional BM25/RRF, cross-encoder)
│   ├── vectorstore.py       # ChromaDB + embedding cache
│   ├── bm25_retriever.py    # Sparse-matrix BM25 + stemming tokenizer
│   ├── chunker.py           # Language-aware text splitting
│   ├── loaders.py           # GitHub, URL, PDF document loaders
│   ├── security.py          # SSRF guard for ingest URLs
│   ├── models.py            # Pydantic response schemas
│   ├── config.py            # Validated settings + fail-closed prod checks
│   ├── database.py          # SQLite — per-session usage, sources, chat history
│   └── retriever_instance.py # Shared singleton + pre-warm
├── frontend/
│   ├── index.html           # Chat UI
│   ├── styles.css           # Dark mode + glassmorphism
│   └── app.js               # SSE client + markdown render
├── evals/
│   ├── tune.py              # DEV sweep + one-time TEST scoring (nDCG@10, bootstrap CIs)
│   ├── e2e.py               # Full /ask pipeline: old vs new defaults, poisoned-doc slice
│   ├── judge.py             # Claude Haiku 5.5 claim-level judge + controls
│   ├── run_evals.py         # Leak-free in-repo fixture (CI regression gate)
│   ├── corpora.py, index_cache.py  # Benchmark loaders + cached embeddings
│   └── results/             # Every number in the Evaluation section
├── scripts/
│   ├── ingest.py            # CLI ingestion tool
│   └── build_eval_corpus.py # Extracts fixture docs, never the answer key
├── tests/
│   ├── conftest.py          # Temp DB/Chroma isolation for the whole suite
│   ├── test_api.py          # API integration tests
│   ├── test_units.py        # Offline unit tests
│   ├── test_retrieval.py    # RRF fusion + rerank ordering + chunk IDs
│   ├── test_eval_integrity.py # Fails if the answer key leaks into the eval corpus
│   └── test_stream.py       # SSE framing + stream fallback
├── .github/workflows/ci.yml # CI/CD pipeline
├── Dockerfile               # Multi-stage production build
├── docker-compose.yml       # One-command deployment
├── requirements.txt         # Python dependencies
├── requirements-eval.txt    # Offline eval extras (datasets, anthropic)
└── pyproject.toml           # Ruff + pytest config
```

---

## Known Limitations

Stated plainly rather than discovered in production:

- **`/metrics` and in-memory rate limiting are per-process.** With more than one
  uvicorn worker or replica, `/metrics` reports whichever process served the
  request, and a `30/minute` limit becomes `30 × workers`. Set
  `RATE_LIMIT_STORAGE_URI=redis://...` to share the limiter; scrape Prometheus
  if you need cross-replica metrics.
- **Ingest jobs live in process memory.** A status poll that lands on a
  different worker returns 404. A shared store or a real task queue is the fix
  once you scale out.
- **SQLite is on the container filesystem.** On a PaaS without a mounted volume
  every redeploy wipes per-session state. Mount persistent storage at
  `/app/data`, or move to Postgres, before treating it as durable.
- **Session ids are unauthenticated.** Anyone who knows a session's UUID can read
  its KB and history — the id is a bearer secret, not a login. Keep it private.
- **The SSRF guard has a DNS-rebinding window.** The address is validated, then
  resolved again by `requests`/`git` when the fetch happens. Redirects are
  refused for the same reason. Pinning the resolved IP through the fetch
  (closing the rebinding window) is the stronger posture.

---

## Roadmap

- [ ] 📚 **Multi-repo support** — switch between ingested repos
- [ ] 📊 **Analytics dashboard** — query patterns, popular docs
- [ ] 🧪 **Identifier-heavy test set**: check whether hybrid search pays off on API-reference docs

---

## License

MIT — see [LICENSE](LICENSE) for details.
