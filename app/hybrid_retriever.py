"""Retrieval funnel: recall → (optional) fusion → (optional) precision.

    ~N chunks
        │
   ┌────┴─ ─ ─ ┐      Stage 1 RECALL    (cheap, wide)  → top-`initial_k` each
   ▼           ▼
 Dense      [BM25]     RETRIEVAL_SPARSE=true
   └────┬─ ─ ─ ┘      Stage 2 FUSION    (free)         → weighted RRF merge
        ▼
  [CrossEncoder]       RERANK_MODE=ce|ce+rrf  Stage 3 PRECISION (expensive)
        ▼
      top-k → LLM

Defaults are dense-only with no reranker: on the DEV benchmarks
(the earlier benchmark (git history, commit 840571d)) the tuned hybrid tied dense (on TEST it was ~1 nDCG
point ahead), and the ms-marco cross-encoder lowered nDCG@10 on both while
adding seconds of CPU per query. The
other stages stay available behind settings, and are unit-tested, so a corpus
where they do help (e.g. identifier-heavy docs) can switch them on.
"""

import logging
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from sentence_transformers import CrossEncoder

from app.bm25_retriever import BM25Retriever
from app.config import get_settings
from app.vectorstore import VectorStore

log = logging.getLogger(__name__)


class HybridRetriever:
    def __init__(self, k_rrf: int | None = None):
        settings = get_settings()
        # RRF fuses on rank, not score, so dense (cosine) and BM25 (unbounded)
        # combine scale-invariantly without per-query tuning.
        self.k_rrf = settings.rrf_k if k_rrf is None else k_rrf
        self.default_initial_k = settings.retrieval_initial_k
        self.use_sparse = settings.retrieval_sparse
        self.dense_weight = settings.rrf_dense_weight
        self.rerank_mode = settings.rerank_mode
        self.vs = VectorStore()
        self.bm25 = BM25Retriever()
        # Guards rebuilds triggered by /ingest while queries are in flight.
        self._bm25_lock = threading.Lock()
        self.rebuild_bm25()
        # Not loaded at all when reranking is off (saves ~90 MB and startup time).
        self.reranker = (
            CrossEncoder(settings.reranker_model) if self.rerank_mode != "none" else None
        )

    def rebuild_bm25(self) -> int:
        """(Re)build the in-memory BM25 index from Chroma. Returns the doc count.

        Called after /ingest so newly added chunks become visible to sparse
        search (dense already queries Chroma live). The Chroma read is inside
        the lock so concurrent rebuilds can't interleave and revert the index —
        snapshot-then-build must be atomic.
        """
        if not self.use_sparse:
            return 0  # dense-only: no sparse index to keep in sync
        with self._bm25_lock:
            result = self.vs.all_documents()
            documents = result.get("documents") or []
            self.bm25.build_index(
                documents,
                result.get("metadatas") or [],
                result.get("ids") or None,
            )
        log.info("BM25 index built: %d docs", len(documents))
        return len(documents)

    def retrieve(
        self, query: str, k: int = 5, initial_k: int | None = None, owner: str | None = None
    ) -> list[dict]:
        """Dense + BM25 → RRF merge → cross-encoder rerank → top-k.

        `owner` scopes retrieval to that session's chunks (`None` searches
        everyone — offline scripts only). Filtered at both recall stages so
        RRF and the reranker only ever see candidates the caller may read.
        """
        t0 = time.perf_counter()
        initial_k = initial_k or self.default_initial_k

        if self.use_sparse:
            # Independent recall stages, so run them in parallel. BM25 keeps its
            # lock because ingestion can replace the index in flight.
            def sparse_search():
                with self._bm25_lock:
                    return self.bm25.search(query, k=initial_k, owner=owner)

            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="retrieval") as pool:
                dense_future = pool.submit(self.vs.query, query, initial_k, None, owner)
                sparse_future = pool.submit(sparse_search)
                dense, sparse = dense_future.result(), sparse_future.result()
        else:
            dense, sparse = self.vs.query(query, k=initial_k, owner=owner), []

        # ── Stage 2: RRF merge ───────────────────────────────
        # Keyed on chunk ID, not text: identical content (shared boilerplate)
        # would otherwise collapse into one entry and mis-attribute a citation.
        rrf_scores: dict[str, float] = {}
        by_id: dict[str, dict] = {}
        for hits, weight in ((dense, self.dense_weight), (sparse, 1.0)):
            for rank, item in enumerate(hits):
                doc_id = item["id"]
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + weight / (self.k_rrf + rank + 1)
                by_id.setdefault(doc_id, item)

        if not rrf_scores:
            return []

        # Rerank the full fused union (already <= 2*initial_k), not a re-sliced
        # top-initial_k: a sparse-only exact match can have a low RRF score yet
        # be the reranker's best pick. Truncating here would hide it from stage 3.
        candidate_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)

        if self.rerank_mode == "none":
            reranked = [(doc_id, rrf_scores[doc_id]) for doc_id in candidate_ids[:k]]
        else:
            # ── Stage 3: cross-encoder rerank ────────────────
            # A cross-encoder sees [query, doc] together, so it's more accurate than
            # a bi-encoder but can't be precomputed — it runs only on the shortlist.
            pairs = [[query, by_id[doc_id]["content"]] for doc_id in candidate_ids]
            scores = self.reranker.predict(pairs)
            reranked = sorted(zip(candidate_ids, scores), key=lambda x: x[1], reverse=True)
            if self.rerank_mode == "ce+rrf":
                # Fuse the reranker's order with the retrieval order (RRF again),
                # so one over-confident CE score can't bury a doc both retrievers
                # ranked highly. The CE logit is kept as the chunk's relevance.
                ce = dict(reranked)
                blend: dict[str, float] = {}
                for order in ([d for d, _ in reranked], candidate_ids):
                    for rank, doc_id in enumerate(order):
                        blend[doc_id] = blend.get(doc_id, 0.0) + 1.0 / (self.k_rrf + rank + 1)
                reranked = [(d, ce[d]) for d in sorted(blend, key=blend.get, reverse=True)]
            reranked = reranked[:k]

        log.info(
            "Hybrid retrieve: dense=%d sparse=%d → %d candidates → %d results in %.0fms",
            len(dense),
            len(sparse),
            len(candidate_ids),
            len(reranked),
            (time.perf_counter() - t0) * 1000,
        )
        # Document *content* is deliberately not logged: ingested material would
        # otherwise flow into the log aggregator on every single query.
        log.debug(
            "Top RRF candidates: %s",
            [(doc_id, round(rrf_scores[doc_id], 4)) for doc_id in candidate_ids[:5]],
        )

        # `rerank_score` orders results but its scale depends on the mode (RRF or
        # CE logit). `relevance` is always 0..1, for the chain's weak-retrieval
        # gate. A BM25-only hit has no cosine; it ranked below every dense
        # candidate, so the lowest dense score is its upper bound.
        cosine = {item["id"]: item.get("score", 0.0) for item in dense}
        floor = min(cosine.values(), default=0.0)

        def relevance(doc_id: str, score: float) -> float:
            if self.rerank_mode == "none":
                return min(1.0, max(0.0, float(cosine.get(doc_id, floor))))
            return 1.0 / (1.0 + math.exp(-float(score)))

        return [
            {
                "id": doc_id,
                "content": by_id[doc_id]["content"],
                "metadata": by_id[doc_id].get("metadata", {}),
                "rerank_score": float(score),
                "relevance": relevance(doc_id, score),
            }
            for doc_id, score in reranked
        ]
