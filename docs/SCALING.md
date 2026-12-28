# Scaling DevDocs AI

**Today it is a single-process app, on purpose.** Run one uvicorn worker on one instance. This page says what breaks past that, and in what order to fix it.

Hybrid search (BM25) is **on by default**, so all four problems apply. Setting `RETRIEVAL_SPARSE=false` avoids problems 1–3, but finds fewer passages.

## What breaks

| # | Problem | Cause in the code | Effect |
|---|---|---|---|
| 1 | **Workers disagree** | The BM25 index lives in each process's memory. `/ingest` rebuilds it only in the worker that ran the job. | The same question returns different results depending on which worker answers, until the others restart. |
| 2 | **O(N) rebuild** | `rebuild_bm25()` reads every chunk of every user from Chroma and re-tokenises it after each ingest or delete. | Cost grows with total chunks: measured 0.3 s for 1,000, 1.2 s for 10,000 and 5.9 s for 39,000 on a laptop, plus the read from Chroma. It holds the index lock, so hybrid queries wait. |
| 3 | **Shared IDF** | Word weights (IDF) and average length are computed over all users' chunks. Results are filtered by owner, so no text leaks. | One user's upload can reorder another user's results. |
| 4 | **Local state** | Chroma files, SQLite, ingest job status, `/metrics` and the default rate limiter all belong to one machine or process. | A second instance cannot see the first one's documents, chats, quota or jobs. |

The daily limit is already safe across workers that share one SQLite file: the check and the increment are a single SQL statement.

## Target design

```mermaid
flowchart LR
    U[Browser] --> LB[Load balancer]
    LB --> A1[API worker 1]
    LB --> A2[API worker N]
    A1 & A2 -->|"1 query: vectors + full text,<br/>WHERE owner = ?"| PG[("Postgres<br/>pgvector + FTS<br/>chats, quota, jobs")]
    A1 & A2 -->|rate limits| R[(Redis)]
    A1 & A2 -->|enqueue ingest| Q[[Job queue]]
    Q --> W[Ingest worker<br/>clone, chunk, embed]
    W -->|"insert only<br/>the new chunks"| PG
```

API workers hold no data, so any worker can answer any request.

## Which fix for BM25?

| Option | Workers agree | Cost per ingest | IDF | Verdict |
|---|---|---|---|---|
| **A. One in-memory index per user** | No, still per process | Only that user's chunks | Per user ✅ | Good first step: small change, fixes 2 and 3 |
| **B. Postgres full-text search** | ✅ | Only the new chunks | None: `ts_rank` is not BM25 | **Chosen target:** also replaces SQLite and Chroma, so it fixes 4 too |
| **C. Sparse vectors (e.g. Qdrant)** | ✅ | Only the new chunks | Per collection, so shared unless split by user | Choose if B loses quality in the evaluation |

## Migration plan

Each step ships alone, and the next starts only when its trigger is real.

1. **Now:** one worker, dense search. Nothing to migrate.
2. **Hybrid is on and rebuilds are slow → option A.** Build a user's index on first query, drop it when they ingest, and cap how many stay in memory.
3. **A second instance is needed → option B.**
   1. Move sessions, quota and chats from SQLite to Postgres. The quota statement works there almost unchanged.
   2. Write new chunks to both Chroma and Postgres (`vector(384)` + `tsvector`, indexed by `owner`), then copy the old ones.
   3. Run `python -m evals.run` against Postgres. Switch reads only if Hit@5 and the edge-case results do not get worse.
   4. Move ingest to a queue and rate limits to Redis (`RATE_LIMIT_STORAGE_URI`), then raise the worker count.
4. **Full-text ranking loses quality → option C** for the keyword half only.

## On Google Cloud Run

The image works as it is (it listens on `$PORT`), with these settings until step 3 is done:

| Setting | Why |
|---|---|
| `--max-instances=1` | Each instance has its own disk, so a second one would not see the first one's data. |
| `--memory=2Gi` | The app uses ~735 MB before any documents, and Cloud Run counts files written to local disk as memory. |
| `--no-cpu-throttling` | Ingest continues after the response is sent; without this its CPU is cut. |
| `--min-instances=1` (costs money) | Otherwise an idle instance is removed, and **documents and chats are lost with it**. They are also lost on every redeploy. |

Do not put the SQLite or Chroma files on a Cloud Storage mount: it does not support the file locking they need. Use Cloud SQL for Postgres instead.
