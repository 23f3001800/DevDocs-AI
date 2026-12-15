# DevDocs AI

**Ask questions about any GitHub repo, docs site or PDF, and get streamed answers with their sources. No sign-up.**

[![CI/CD](https://github.com/23f3001800/DevDocs-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/23f3001800/DevDocs-AI/actions) [![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue?logo=python)](https://python.org) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

| Demo | Architecture |
|:---:|:---:|
| <img src="assets/demo.gif" width="440" alt="Asking DevDocs AI a question and getting a cited answer" /> | <img src="assets/pipeline-flow.svg" width="440" alt="Ingest and query pipeline" /> |

| **0.60 → 0.85** | **0.41 → 0.52** | **0 s reranking** |
|:---:|:---:|:---:|
| Search quality (nDCG@10), 500 held-out StackOverflow questions | Answer claims backed by the sources, 60 questions | Was ~6.5 s per query on a laptop CPU |

**Retrieval mode chosen by eval:** dense search is the default; hybrid (BM25) and reranking are settings for corpora where the eval favours them. [Evaluation and limits](docs/EVALUATION.md) · [Scaling plan](docs/SCALING.md)

---

## How It Works — Anonymous Per-Session

There is **no login, no account, no roles**. The server issues an opaque, signed `HttpOnly`, `SameSite=Lax` session cookie. The browser sends it automatically; client-supplied owner identifiers are ignored, so changing a header cannot impersonate another session.
The verified session is the owner of everything:

- **Private knowledge base** — chunks you ingest are visible only to your session.
- **Private chat history** — conversations and messages are scoped to your session.
- **Free daily limit** — each session gets `FREE_DAILY_LIMIT` (default **5**) free questions per UTC day on the server's Gemini key. The check is atomic, and only delivered answers count.
- **BYOK to continue** — send your own Gemini key as `X-Api-Key` and the daily limit no longer applies (your key, your quota).

**LLM order in production: Gemini → OpenRouter.** Gemini answers first (`GEMINI_MODEL`; `.env.example` and `render.yaml` set `gemini-2.5-flash`). If it fails before the first token (quota, outage), OpenRouter (`gpt-4o-mini`) answers instead. A stream that has already started is never restarted on another provider. No Anthropic model runs in production: Claude Haiku is only the offline evaluation judge, it is not in the runtime image, and a test enforces this. Without a Gemini key the app uses a mock provider for local/offline work, and refuses to boot in production.

---

## Key Features

| Feature | Implementation |
|---------|---------------|
| 🔍 **Tuned Retrieval** | MiniLM dense search over 1,000-char chunks, chosen from 32 benchmarked configs |
| 🧪 **Optional Hybrid + Rerank** | Tuned BM25 (stemming, weighted RRF) and a cross-encoder, one setting away; off by default because they did not beat dense on the dev benchmarks |
| ⚡ **Streaming Answers** | Server-Sent Events, real-time token delivery (measure TTFT with `python -m evals.run_evals --ttft 3`) |
| 🧑‍💻 **Anonymous sessions** | Signed HttpOnly cookie scopes a private KB + chat history — no account required |
| 🔑 **BYOK** | Bring your own Gemini key to answer past the free daily limit |
| 🐳 **Production Docker** | Multi-stage, non-root, HEALTHCHECK, CPU-only torch, models baked in |
| 📈 **Observability** | Optional LangSmith tracing + embedding cache metrics |
| 🚀 **Fast first start** | Models are baked into the image, so nothing downloads at runtime. They load on the first question; `RETRIEVER_WARMUP_ENABLED=true` loads them at startup |

---

## Architecture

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
| **Sparse Search** (optional) | BM25 as a SciPy sparse matrix, Snowball stemming | Exact-token matching for identifier-heavy corpora; tied dense on the dev benchmarks, so off by default |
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
│   ├── requests_shipped.py  # Outside check: Requests code + PDF
│   ├── relevance_gate.py    # Chooses the weak-retrieval cutoff
│   ├── golden_runner.py, run_ablation.py, requests_*.py, gemini_generation.py  # Nov 2026 Requests run
│   ├── corpora.py, index_cache.py  # Benchmark loaders + cached embeddings
│   └── results/             # Raw numbers behind docs/EVALUATION.md
├── docs/                    # EVALUATION.md (all tables) + SCALING.md
├── output/pdf/              # Requests benchmark: PDF, questions, raw results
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

The plan for running more than one instance is in [docs/SCALING.md](docs/SCALING.md).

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
- **A session is a cookie, not an account.** The cookie is signed, so it cannot be
  forged or changed to another user's, but anyone who steals it has that session,
  and clearing cookies loses the documents and history.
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
