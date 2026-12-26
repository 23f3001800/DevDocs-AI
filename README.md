# DevDocs AI

**Ask questions about any GitHub repo, docs site or PDF, and get streamed answers with their sources. No sign-up.**

[![CI/CD](https://github.com/23f3001800/DevDocs-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/23f3001800/DevDocs-AI/actions) [![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue?logo=python)](https://python.org) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

| Demo | Architecture |
|:---:|:---:|
| <img src="assets/demo.gif" width="440" alt="Asking DevDocs AI a question and getting a cited answer" /> | <img src="assets/pipeline-flow.svg" width="440" alt="Ingest and query pipeline" /> |

| **0.85** | **89%** | **52%** |
|:---:|:---:|:---:|
| Search score (nDCG@10) on 500 unseen StackOverflow questions; 0.40 on 506 Webmasters questions | Right answer is in the 5 chunks the LLM reads (StackOverflow) | Answer claims backed by the sources, 60 questions |

**Retrieval mode chosen by eval:** dense search is the default; hybrid (BM25) and reranking are settings for corpora where the eval favours them. [Evaluation and limits](docs/EVALUATION.md) · [Scaling plan](docs/SCALING.md)

---

## How it works

1. **Add a source.** Give it a GitHub repo, a docs URL or a PDF. The text is split into chunks, turned into vectors with MiniLM and stored in ChromaDB.
2. **Ask a question.** The app finds the 5 chunks closest in meaning to your question.
3. **Get an answer.** Gemini writes an answer from those chunks only, streamed word by word, with the source paths listed.
4. **If Gemini fails** before the first word, OpenRouter answers instead.

**No accounts.** Your browser gets a signed cookie, and your documents and chats belong to that cookie. Each session gets 5 free questions a day (`FREE_DAILY_LIMIT`); failed answers are not counted. To continue past the limit, add your own Gemini key in the app.

---

## Quick start

**1. Install**

```bash
git clone https://github.com/23f3001800/DevDocs-AI.git
cd DevDocs-AI
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

**2. Add your key**

```bash
cp .env.example .env      # then set GOOGLE_API_KEY in .env
```

Without a key the app still runs, but gives mock answers.

**3. Run**

```bash
uvicorn app.main:app --reload --env-file .env
```

**4. Use it**

Open http://localhost:8000, go to **Ingest Docs**, add a source, then ask a question in **Chat**. API docs are at http://localhost:8000/docs.

**Or use Docker** instead of steps 1 and 3: `docker compose up --build`

> `scripts/ingest.py` is for debugging. Documents added with it have no owner, so they do not appear in anyone's chat.

---

## Observability

| What | What it shows | How to see it |
|---|---|---|
| **Details on each answer** | Search time, writing time, time to first word, confidence, sources | Under every answer in the chat |
| **Metrics** | Requests, errors, p50 and p95 latency, time to first word, LLM calls, which provider answered | **Metrics** page, or `GET /metrics` |
| **Logs** | Each request, search and failure, without document text | Server output; set the level with `LOG_LEVEL` |
| **LangSmith traces** (optional) | Search and each LLM call as separate steps, with timing, tokens and errors | Off until you add a key; see below |

**Find one request:** every response has an `X-Request-Id` header. The same ID is in square brackets on that request's log lines, and in its trace as `request_id`.

**Turn on LangSmith:**

1. In [LangSmith](https://smith.langchain.com), create an agent with the ID `devdocs-ai`, and an API key.
2. Paste the key into `LANGSMITH_API_KEY` in `.env`. The other settings are already in `.env.example`.
3. If you have an old `LANGCHAIN_PROJECT` or `LANGSMITH_PROJECT`, remove it. LangSmith records nothing when both a project and an agent are set.
4. Restart with the command above. The `--env-file .env` part is needed: without it, tracing stays off.

Each question becomes one trace, and each chat becomes one thread:

```text
ask_stream
├── retrieve      files found and their scores
└── llm_stream    one per provider tried, so a fallback is visible
```

**Good to know:** traces send questions, answers and file names to LangSmith. They do not send document text, session IDs or users' own API keys, though an answer may quote a document. `/metrics` is public, counts one process only, and resets on restart.

---

## Deploy

The Docker image runs in production mode and needs these settings:

| Variable | Needed? | Why |
|---|---|---|
| `GOOGLE_API_KEY` | **Required** | The app will not start without it |
| `SESSION_SECRET` | **Required**, 32+ characters | Signs the session cookies; the app will not start without it |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | The small model the evaluation was run with: cheap, and enough for answering from given text |
| `OPENROUTER_API_KEY` | Recommended | Without it there is no fallback when Gemini fails |
| `ALLOWED_ORIGINS` | Recommended | Defaults to `*`; set it to your site's address |

The app uses **about 735 MB of RAM** before any documents, so choose a host with at least 1 GB. For Google Cloud Run settings, see [docs/SCALING.md](docs/SCALING.md#on-google-cloud-run).

<details>
<summary><strong>Compare hosts</strong></summary>

| Host | Free RAM | Fits? | Notes |
|---|---|---|---|
| Hugging Face Spaces (Docker) | 16 GB, 2 vCPU | ✅ with PRO | Docker Spaces need a PRO subscription (free accounts get HTTP 402). `python scripts/deploy_hf_space.py` deploys it. |
| Google Cloud Run | set per service (1 GiB+) | ✅ | Free monthly allowance, but needs a billing account; scales to zero, so the first request after idle waits for the models to load. |
| Render (`render.yaml`) | 512 MB | ❌ on free/starter | The blueprint works as-is on the paid `standard` plan (2 GB). |
| Koyeb / Railway / Fly | ≤ 512 MB or trial credit | ❌ | |

**Render:** Dashboard → New → Blueprint → select this repo. `render.yaml` builds the Dockerfile, generates `SESSION_SECRET`, and prompts for `GOOGLE_API_KEY` and `OPENROUTER_API_KEY`. Change `plan: free` to `standard` before deploying, or the service will hit the 512 MB limit.

</details>

Without a persistent disk, documents and chats are lost when the container restarts.

---

## API

<details>
<summary><strong>Endpoints and example</strong></summary>

The first request receives a signed session cookie. Send `X-Api-Key: <your-gemini-key>` to use your own key and skip the daily limit.

### Query

```bash
curl -c /tmp/devdocs-cookie.txt -b /tmp/devdocs-cookie.txt -X POST http://localhost:8000/ask \
  -H "Accept: text/event-stream" \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I create a POST endpoint in FastAPI?", "k": 5}'
```

Responses stream as **Server-Sent Events**: `meta` (conversation id), `status`,
`token` (`{"text": "..."}`), `sources` (`{"sources": [...]}`), `metrics` (timings),
then `done`. A failure mid-stream — including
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
| `/health` | GET | Liveness check (does not touch the database) |

</details>

---

## Tech stack

| Part | Choice | Why |
|---|---|---|
| **LLM** | Gemini, then OpenRouter (`gpt-4o-mini`) | Low cost, and answers continue when Gemini is down. No Anthropic model runs in production |
| **Embeddings** | all-MiniLM-L6-v2 | Beat bge-small-en-v1.5 in our tests (+0.061 nDCG@10) |
| **Vector database** | ChromaDB | Runs inside the app, no separate server |
| **Keyword search** (off) | BM25, `RETRIEVAL_SPARSE=true` | Tied with dense search on the tuning data |
| **Reranker** (off) | ms-marco cross-encoder, `RERANK_MODE=ce` | Lowered quality on developer Q&A and took seconds per question |
| **Backend** | FastAPI + SQLite | Streaming, with chats and usage in one file |
| **Evaluation** | Public benchmarks + Claude Haiku 5.5 as judge | The judge comes from a different company than the model it grades |
| **CI** | GitHub Actions | Lint → tests → search-quality check → Docker build |

<details>
<summary><strong>Project structure</strong></summary>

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
│   ├── e2e.py               # Full /ask pipeline: two setups compared, poisoned-doc slice
│   ├── judge.py             # Claude Haiku 5.5 claim-level judge + controls
│   ├── run_evals.py         # Leak-free in-repo fixture (CI regression gate)
│   ├── requests_shipped.py  # Outside check: Requests code + PDF
│   ├── relevance_gate.py    # Chooses the weak-retrieval cutoff
│   ├── golden_runner.py, run_ablation.py, requests_*.py, gemini_generation.py  # Runner for the saved results in output/pdf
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

</details>

---

## Known limitations

- **One instance only.** Documents, chats, job status and metrics live on one machine. The plan to grow is in [docs/SCALING.md](docs/SCALING.md).
- **The default is not best for every document type.** On the one PDF manual we tested, smaller chunks worked better. See [docs/EVALUATION.md](docs/EVALUATION.md#5-other-documents-it-is-not-always-dense).
- **A session is a cookie, not an account.** It cannot be forged, but anyone who steals it has that session, and clearing cookies loses the documents and chats.
- **URL safety check has a small gap.** Private addresses are blocked, but the address is looked up again when the page is fetched (DNS rebinding).

---

## License

MIT. See [LICENSE](LICENSE).
