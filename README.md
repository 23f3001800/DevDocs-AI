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
- **Hybrid retrieval** (dense + sparse + reranking) for precision
- **Gemini** for grounded, citation-backed answers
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

Gemini is the only LLM provider. Without a server key the app falls back to a mock provider for local/offline work, and refuses to boot in production.

---

## Key Features

| Feature | Implementation |
|---------|---------------|
| 🔍 **Hybrid Search** | Dense embeddings (MiniLM) + BM25 sparse + RRF fusion |
| 🎯 **Cross-Encoder Reranking** | ms-marco-MiniLM-L-6-v2 for final precision |
| ⚡ **Streaming Answers** | Server-Sent Events, real-time token delivery (~300ms TTFT) |
| 🧑‍💻 **Anonymous sessions** | Signed HttpOnly cookie scopes a private KB + chat history — no account required |
| 🔑 **BYOK** | Bring your own Gemini key to answer past the free daily limit |
| 🐳 **Production Docker** | Multi-stage, non-root, HEALTHCHECK, CPU-only torch, models baked in |
| 📈 **Observability** | Optional LangSmith tracing + embedding cache metrics |
| 🚀 **Zero Cold Start** | Models baked into the image + pre-warmed on startup |

---

## Evaluation

### Independent open-source benchmark

The Requests repository at revision `3c7baaa05ab4aa49cc819ce3a819d260de19c157` is evaluated separately from the official 125-page Requests 2.34.2 documentation PDF downloaded from Read the Docs. Application chunking and isolated Chroma collections contain 248 code chunks and 423 PDF chunks. Code uses the configured 1200/100 character settings, and PDF text uses 600/60. Questions and reference answers remain in evaluation files. The PDF, extracted text, checksum, and raw rankings are saved under `output/pdf/`.

| Corpus / strategy | Chunk / overlap | Recall@5 | MRR | Local retrieval ms |
|---|---:|---:|---:|---:|
| Requests code / Dense | 1200 / 100 | 1.000 | 0.877 | 37 |
| Requests code / BM25 | 1200 / 100 | 0.870 | 0.625 | 2 |
| Requests code / Hybrid | 1200 / 100 | 1.000 | 0.811 | 8 |
| Requests code / Reranking | 1200 / 100 | 0.913 | 0.828 | 4685 |
| Official PDF / Dense | 600 / 60 | 0.891 | 0.641 | 6 |
| Official PDF / BM25 | 600 / 60 | 0.587 | 0.501 | 1 |
| Official PDF / Hybrid | 600 / 60 | 0.739 | 0.688 | 6 |
| Official PDF / Reranking | 600 / 60 | 0.870 | 0.835 | 2399 |

These 25-case results average retrieval quality over 23 answerable cases. Two absent-answer questions are retained separately. Code labels identify source files. Official PDF labels identify physical evidence pages, including multiple pages where required. Code Recall@5 equals Hit Rate@5 because each answerable code question has one labeled file. Code unique-document Precision@5 consequently equals Recall@5 divided by five. Per-question rankings and MRR distinguish ordering differences.

### External Generation Quality - LLM-as-a-Judge

| Corpus / strategy | Evaluation method | Generator / judge model | Cases | Correctness (LLM judge) | Faithfulness (LLM judge) | Citation correctness (LLM judge) | False abstentions / 23 | Unsupported answers / 2 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Requests code / Dense | LLM-as-a-Judge | Gemini 3.1 Flash Lite / same | 25 | 0.952 | 1.000 | 1.000 | 3 | 0 |
| Requests code / BM25 | LLM-as-a-Judge | Gemini 3.1 Flash Lite / same | 25 | 0.772 | 0.932 | 0.912 | 9 | 0 |
| Requests code / Hybrid | LLM-as-a-Judge | Gemini 3.1 Flash Lite / same | 25 | 0.884 | 0.976 | 0.960 | 2 | 0 |
| Requests code / Reranking | LLM-as-a-Judge | Gemini 3.1 Flash Lite / same | 25 | 0.888 | 0.992 | 0.960 | 2 | 0 |
| Official PDF / Dense | LLM-as-a-Judge | Gemini 3.1 Flash Lite / same | 25 | 0.980 | 0.992 | 0.992 | 0 | 0 |
| Official PDF / BM25 | LLM-as-a-Judge | Gemini 3.1 Flash Lite / same | 25 | 0.924 | 1.000 | 1.000 | 5 | 0 |
| Official PDF / Hybrid | LLM-as-a-Judge | Gemini 3.1 Flash Lite / same | 25 | 0.952 | 1.000 | 1.000 | 1 | 0 |
| Official PDF / Reranking | LLM-as-a-Judge | Gemini 3.1 Flash Lite / same | 25 | 0.956 | 1.000 | 1.000 | 0 | 0 |

Each case uses one Gemini API call to generate an answer and another to judge correctness against the reference answer, faithfulness against retrieved contexts, and citation correctness against cited sources. Judge scores range from 0 to 1 and are averaged over all 25 cases per row. Generator and judge share `gemini-3.1-flash-lite`, which can introduce correlated errors and self-evaluation bias. False abstentions count `has_answer=false` on the 23 labeled answerable cases. Unsupported answers count `has_answer=true` on the two labeled absent-answer cases. Those two counts use deterministic checks of the generated flags.

The run completed November 11, 2026 with 200 generated answers, 200 completed API judgments, and 408 recorded attempts including interrupted or failed calls. Requests were paced eight seconds apart. Explicit JSON schemas were introduced after one malformed judge response, and completed earlier responses were retained. API responses, contexts, references, usage, and judge explanations are checkpointed in `output/pdf/gemini-generation.json`. Fallback is disabled. The generation comparison supplies each strategy's retrieved contexts directly to Gemini and bypasses the application's relevance gate. Answerable cases reuse the saved retrieval chunks. Absent-answer cases use fresh isolated retrieval because earlier retrieval files excluded them. Retrieval Recall, Precision, Hit Rate, and MRR use deterministic evidence-ID comparisons. These generation scores use one sample per case and same-model API judgments.

### External Candidate and Context Ablation

Candidate K is the depth of each retrieval branch before union and reranking. Measurements use the application cross-encoder and Chroma retrieval path.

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

The tables use the full fresh 25-question remeasurement completed November 10, 2026. Four retrieval configurations were completed before interruption and retained from the fresh run begun November 9. Remaining configurations were measured after rebuilding the databases. Raw results including exact chunk IDs are in `output/pdf/official-remeasure.json`. The previous run remains in `official-results.json`. Latencies are single-pass local CPU measurements with application embedding caching enabled.

Candidate depths 20 and 40 share recall while exact top-five chunk ordering differs on 5 of 23 code questions and 6 of 23 PDF questions. For PDF REQ-01, K=20 returns pages 20, 90, 22, 89, 36 and K=40 returns 20, 90, 22, 34, 89. Both include required page 20. For REQ-04, both find page 21 and miss required page 22, producing recall 0.500 despite changes in remaining results. File/page labels cannot establish whether each chunk contains the exact answer evidence.

Fresh builds showed variation. Code Dense Recall@5 changed from 0.957 to 1.000, and candidate-5/final-3 recall changed from 0.870 to 0.913. The cause of cross-build ranking variation has not been isolated. Consult per-question rankings alongside the aggregate scores.

The audit fixed two runner flaws. Existing result keys previously skipped computation automatically. Use `--force --results-file official-remeasure.json` to recompute. An expired checkout could produce an empty code corpus, so missing source files now cause an error. Historical in-memory chunk sweeps in `results.json` refer to the generated PDF and remain separate from official-PDF measurements.

Reproduce database-backed retrieval with `python -m evals.requests_remaining /path/to/requests output/pdf --retrieval-only`. Configure real provider credentials and omit `--retrieval-only` to attempt generation. Pin the official PDF using `official-manifest.json`. Extracted PDF text is loaded page by page with pypdf, then passed through application chunking and vector persistence. The external tables supersede recommendations inferred from the historical synthetic fixture below.

### Historical synthetic fixture

The following historical numbers use an isolated 13-document fixture and 25 questions (23 answerable, two intentionally unanswerable). The 20-question core set is also retained for regression comparison. The fixture excludes its test matrix and answer-key pages to prevent evaluation leakage.

Run the evaluation yourself:
```bash
# Standard eval (default Hybrid + Reranking config)
python -m evals.run_evals

# Compare all four retrieval strategies side-by-side
python -m evals.run_evals --compare

# Include streaming time-to-first-token measurement
python -m evals.run_evals --ttft --ttft-runs 3

# JSON output for CI pipelines
python -m evals.run_evals --compare --json

# Clean, isolated retrieval ablation: robust 20-question core
python -m evals.run_ablation --dataset data/eval_dataset.json

# Clean, isolated retrieval ablation: 25-question extended set
python -m evals.run_ablation --dataset data/eval_dataset_25.json
```

### Retrieval Quality

We measure whether the retriever surfaces the right documents before the LLM ever sees them.

| Configuration | Recall@5 | Precision@5 | Hit Rate@5 | MRR | Warm Latency (ms) |
|---|---:|---:|---:|---:|---:|
| **Dense** (MiniLM) | 0.885 | 0.252 | 0.957 | **0.957** | 31 † |
| **BM25** | **0.928** | **0.270** | **1.000** | 0.900 | 24 |
| **Hybrid** (Dense + BM25 + RRF) | **0.928** | **0.270** | **1.000** | 0.936 | **21** |
| **Hybrid + Reranking** | **0.928** | **0.270** | **1.000** | **0.957** | 483 |

- **Recall@5** — fraction of ground-truth documents found in the top 5 results. BM25 and both hybrid variants find 0.928 of the required documents on the extended set.
- **Precision@5** — intentionally modest because most questions have only one or two relevant documents but the system returns five results. The corrected metric always divides by the requested `K`; duplicate chunks no longer shrink the denominator and inflate precision.
- **Hit Rate@5** — did *any* relevant document appear? Both hybrid variants hit all 23 answerable questions; the two unanswerable cases are scored separately.
- **MRR** — reciprocal rank of the first correct result. Reranking raises Hybrid from 0.936 to 0.957, but adds about 462 ms on this CPU run.

†*Dense latency excludes the first-run cold-start (model loading, API init). Steady-state latency is comparable to BM25.*

### Generation Quality (Grounding — LLM-backed baseline)

These values are the last LLM-backed 20-case baseline. They are intentionally not presented as results from the new 25-case retrieval-only run: rerunning generation requires a configured provider key and 100 model calls for the four-strategy comparison.

We measure whether the LLM's answer is actually grounded in the retrieved context — not hallucinated.

| Configuration | Keyword Coverage | Citation Coverage | Answerability | False Abstentions | Unsupported Answers |
|---|---:|---:|---:|---:|---:|
| **Dense** | **0.546** | 1.000 | 1.000 | 0 / 19 | 0 / 1 |
| **BM25** | 0.486 | 1.000 | 1.000 | 0 / 19 | 0 / 1 |
| **Hybrid** | 0.517 | 1.000 | 1.000 | 0 / 19 | 0 / 1 |
| **Hybrid + Reranking** | 0.532 | 1.000 | 1.000 | 0 / 19 | 0 / 1 |

### Retrieval Choice Ablation

| Experiment | Candidate K | Final K | Chunk / overlap | Recall@K | Precision@K | MRR | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fast, narrow context | 3 | 3 | 600 / 60 | 0.885 | **0.420** | 0.913 | **200** |
| Shallow candidates | 3 | 5 | 600 / 60 | **0.928** | 0.270 | 0.922 | 180 |
| Moderate candidates | 5 | 5 | 600 / 60 | 0.907 | 0.261 | 0.913 | 297 |
| **Recommended fixture balance** | **8** | **5** | **600 / 60** | **0.928** | **0.270** | **0.957** | 425 |
| Full fixture depth | 13 | 5 | 600 / 60 | **0.928** | **0.270** | **0.957** | 688 |
| Recall-focused | 13 | 8 | 600 / 60 | **0.948** | 0.179 | **0.957** | 600 |
| Very small chunks | 10 | 5 | 128 / 0 | 0.822 | 0.235 | 0.891 | 381 |
| Small chunks | 10 | 5 | 256 / 0 | 0.863 | 0.252 | 0.935 | 465 |
| Small chunks + overlap | 10 | 5 | 256 / 64 | 0.863 | 0.252 | 0.935 | 540 |
| **Recommended text chunks** | **10** | **5** | **400 / 40** | **0.928** | **0.270** | **0.957** | 456 |
| Current production chunks | 10 | 5 | 600 / 60 | **0.928** | **0.270** | **0.957** | **449** |

The old candidate depths 20 and 40 were identical because the fixture has only 13 documents; both exhausted the corpus. The old 600 and 800 character chunk variants were also effectively identical because every fixture document is at most 530 characters. The corrected ranges cross actual corpus boundaries. The 256/0 and 256/64 rows still match because the recursive splitter produced the same 25 chunks for both settings; in this fixture, overlap changed neither chunk membership nor ranking.

### Dataset Robustness Check

| Dataset | Questions | Answerable / Unanswerable | Hybrid + Rerank Recall@5 | Precision@5 | Hit Rate@5 | MRR |
|---|---:|---:|---:|---:|---:|---:|
| Core | 20 | 19 / 1 | 0.913 | 0.274 | 1.000 | 0.947 |
| Extended | 25 | 23 / 2 | **0.928** | 0.270 | 1.000 | **0.957** |

Question sets and evidence labels are maintained in the evaluation files.

- **Keyword Coverage** — what fraction of key concepts from the ground-truth answer appear in the LLM's response. Dense scored highest (0.546); reranking was close at 0.532.
- **Citation Coverage** — does the LLM cite its sources in the structured JSON output? 1.000 = the model always returns source file paths alongside its answer. This is enforced by the strict JSON prompt format in `chain.py`.
- **Answer Failures** — cases where the LLM set `has_answer=false`. Zero failures across all configurations.
- **RAGAS faithfulness / answer relevancy** — supported via `--ragas` flag (requires LLM-as-judge calls). Not included in the table above because the free-tier quota is too low for reliable batch evaluation. When API budget permits, run `python -m evals.run_evals --ragas`.

### System Performance

| Metric | Value | Notes |
|---|---|---|
| **End-to-end latency** | 1,495 – 1,694 ms | Clean fixture via OpenRouter; reranking adds ~200ms |
| **TTFT (time-to-first-token)** | ~300 ms (warm) | Via SSE streaming; measured with `--ttft` flag |
| **TTFT (cold / rate-limited)** | 40–55 s | When Gemini quota is exhausted and the OpenRouter fallback activates, the Gemini SDK retry-sleep dominates TTFT |

- Latency is measured end-to-end: retrieval + LLM generation + JSON parsing.
- TTFT is the time from request to the first streamed token arriving at the client. The warm-cache number (~300 ms) is what users experience under normal conditions.
- The cold/rate-limited TTFT is a known consequence of the Gemini SDK's built-in retry backoff. The OpenRouter fallback catches it — but the SDK sleeps first.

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
<summary><strong>2 · Retrieve with two signals</strong></summary>

Each question runs through semantic dense search and keyword-sensitive BM25 search. Reciprocal Rank Fusion merges both rankings.

</details>

<details>
<summary><strong>3 · Rerank and generate</strong></summary>

A CrossEncoder reranks candidates before Gemini streams a grounded answer and its source paths over Server-Sent Events.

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

`docker compose` overrides `APP_ENV` to `development` for local runs.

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
| **LLM** | Gemini (`gemini-2.5-flash`) | Fast, cheap, long context; single-provider by design |
| **Embeddings** | all-MiniLM-L6-v2 | Fast, 384-dim, great quality/speed tradeoff |
| **Vector DB** | ChromaDB | Persistent, embedded, zero-config |
| **Sparse Search** | BM25 (rank_bm25) | Catches keyword matches that dense embeddings miss |
| **Reranker** | CrossEncoder ms-marco | Final precision gate — 10x more accurate than bi-encoder |
| **Framework** | FastAPI | Async, streaming, auto OpenAPI docs |
| **Sessions** | SQLite (per signed cookie owner) | Private KB + chat history, no accounts |
| **Tracing** | LangSmith (optional) | Full observability for LLM calls |
| **CI/CD** | GitHub Actions | lint → test → Docker → Azure |
| **Deploy** | Docker + Azure App Service | Multi-stage, non-root, CPU-only torch (~1.5 GB saved) |

---

## Project Structure

```
DevDocs-AI/
├── app/
│   ├── main.py              # FastAPI app — routes, sessions, middleware
│   ├── chain.py             # RAG chain — retrieval → Gemini → response
│   ├── llm_providers.py     # Gemini provider + mock fallback + streaming
│   ├── hybrid_retriever.py  # Dense + BM25 + RRF + CrossEncoder
│   ├── vectorstore.py       # ChromaDB + embedding cache
│   ├── bm25_retriever.py    # BM25 sparse search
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
├── scripts/
│   └── ingest.py            # CLI ingestion tool
├── tests/
│   ├── conftest.py          # Temp DB/Chroma isolation for the whole suite
│   ├── test_api.py          # API integration tests
│   ├── test_units.py        # Offline unit tests
│   ├── test_retrieval.py    # RRF fusion + rerank ordering + chunk IDs
│   └── test_stream.py       # SSE framing + stream fallback
├── .github/workflows/ci.yml # CI/CD pipeline
├── Dockerfile               # Multi-stage production build
├── docker-compose.yml       # One-command deployment
├── requirements.txt         # Python dependencies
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
- [ ] 🧪 **A/B testing** — compare retrieval strategies

---

## License

MIT — see [LICENSE](LICENSE) for details.
