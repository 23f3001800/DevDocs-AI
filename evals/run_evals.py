"""Leak-free evaluation of the DevDocs AI retrieval (and optionally answer) pipeline.

What makes it honest
--------------------
1. **Corpus ≠ answer key.** Only `data/eval_corpus.json` (the 13 evidence docs,
   extracted by `scripts/build_eval_corpus.py`) is indexed. The questions,
   expected doc IDs and reference answers in `data/eval_dataset*.json` never
   enter the index. `check_no_leakage` enforces this before every run.
2. **Isolated index.** The corpus is embedded into a throwaway Chroma directory,
   so whatever else lives in your local `./chroma_db` cannot help or hurt.
3. **Relevance from metadata, not text matching.** A retrieved chunk counts as
   relevant only if its `doc_id` metadata is in the ground truth.
4. **Unanswerable cases are scored separately.** TC-13 and TC-25 have no relevant
   doc; they are excluded from retrieval averages and scored as abstention tests.
5. **No tuning here.** All retrieval knobs are the app's defaults, which were
   chosen on other corpora (evals/tune.py).

    python -m evals.run_evals                # retrieval table, all 5 configs
    python -m evals.run_evals --answers      # + LLM answers for the shipped config
    python -m evals.run_evals --json --out evals/results/latest.json
"""

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

from evals.metrics import (
    calculate_hit_rate,
    calculate_keyword_coverage,
    calculate_mrr,
    calculate_recall_at_k,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "data" / "eval_dataset_25.json"
DEFAULT_CORPUS = ROOT / "data" / "eval_corpus.json"
SHIPPED = "Dense"  # app defaults (app/config.py), tuned by evals/tune.py

# Strings that only appear in the answer-key part of the fixture PDF.
_ANSWER_KEY_MARKERS = ("Expected docs", "Ground-truth answer", "Why this case exists", "TC-")


# ── Data loading + leakage guard ─────────────────────────────────────────────


def load_json(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path} must contain a non-empty JSON list")
    return data


def load_cases(path: Path) -> list[dict]:
    """Read a case list. `{"extends": "base.json", "cases": [...]}` adds to a base set."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "extends" in raw:
        cases = [*load_json((path.parent / raw["extends"]).resolve()), *raw["cases"]]
    else:
        cases = load_json(path)
    ids = [case.get("case_id") for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path} has missing or duplicate case_ids")
    required = {"question", "ground_truth_doc_ids", "ground_truth_answer"}
    for index, case in enumerate(cases):
        missing = required - case.keys()
        if missing:
            raise ValueError(f"Case {index} is missing: {', '.join(sorted(missing))}")
    return cases


def check_no_leakage(corpus: list[dict], cases: list[dict]) -> None:
    """Fail loudly if any part of the answer key could be retrieved."""
    corpus_ids = {doc["doc_id"] for doc in corpus}
    problems = []
    for doc in corpus:
        text = doc["text"]
        problems += [f"{doc['doc_id']}: contains {m!r}" for m in _ANSWER_KEY_MARKERS if m in text]
        # A doc mentioning another doc's ID would let ID-string matching cheat.
        problems += [f"{doc['doc_id']}: mentions id {i}" for i in corpus_ids if i in text]
    normalised = " ".join(" ".join(d["text"] for d in corpus).lower().split())
    for case in cases:
        if " ".join(case["question"].lower().split()) in normalised:
            problems.append(f"{case.get('case_id')}: question appears verbatim in corpus")
        unknown = set(case["ground_truth_doc_ids"]) - corpus_ids
        if unknown:
            problems.append(f"{case.get('case_id')}: unknown ground-truth ids {sorted(unknown)}")
    if problems:
        raise ValueError("Evaluation leakage / integrity check failed:\n  " + "\n  ".join(problems))


def build_isolated_index(corpus: list[dict], collection: str = "eval_fixture") -> str:
    """Point the app at a fresh temp Chroma dir and ingest only the corpus.

    Must run before any retriever is constructed: settings and the Chroma
    client are process-wide singletons.
    """
    tmp = tempfile.mkdtemp(prefix="devdocs-eval-")
    os.environ["CHROMA_PATH"] = tmp
    os.environ["CHROMA_COLLECTION"] = collection

    from langchain_core.documents import Document

    from app.chunker import chunk_documents
    from app.config import get_settings
    from app.vectorstore import VectorStore

    get_settings.cache_clear()
    docs = [
        Document(
            page_content=doc["text"],
            metadata={
                "doc_id": doc["doc_id"],
                "source": collection,
                "file_path": doc.get("source_path", doc["doc_id"]),
                "file_type": doc.get("file_type", "md"),
            },
        )
        for doc in corpus
    ]
    chunks, store = chunk_documents(docs), VectorStore()
    for start in range(0, len(chunks), 4000):  # Chroma caps a single upsert batch
        store.upsert(chunks[start : start + 4000])
    return tmp


# ── Retrieval configurations ────────────────────────────────────────────────
# Every ablation reuses the shipped HybridRetriever's own components (same
# embedder, BM25 index, RRF constant, candidate depth and reranker), so the
# only thing that differs between rows is which stages are switched on.


class Ablation:
    """Retrieval variants over the same isolated index, for comparison only.

    Owns its BM25 index and cross-encoder (the shipped retriever is dense-only
    and loads neither), and uses the same weighted RRF as app/hybrid_retriever.
    """

    _bm25 = None
    _reranker = None

    def __init__(self, hybrid, dense: bool, sparse: bool, rerank: bool):
        self.hr, self.dense, self.sparse, self.rerank = hybrid, dense, sparse, rerank

    @classmethod
    def _sparse_index(cls, hr):
        if cls._bm25 is None:
            from app.bm25_retriever import BM25Retriever

            docs = hr.vs.all_documents()
            cls._bm25 = BM25Retriever()
            cls._bm25.build_index(docs["documents"], docs["metadatas"], docs["ids"])
        return cls._bm25

    @classmethod
    def _cross_encoder(cls):
        if cls._reranker is None:
            from sentence_transformers import CrossEncoder

            from app.config import get_settings

            cls._reranker = CrossEncoder(get_settings().reranker_model)
        return cls._reranker

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        hr, depth = self.hr, self.hr.default_initial_k
        lists = []
        if self.dense:
            lists.append((hr.vs.query(query, k=depth), hr.dense_weight))
        if self.sparse:
            lists.append((self._sparse_index(hr).search(query, k=depth), 1.0))
        scores: dict[str, float] = {}
        by_id: dict[str, dict] = {}
        for hits, weight in lists:
            for rank, item in enumerate(hits):
                scores[item["id"]] = scores.get(item["id"], 0.0) + weight / (hr.k_rrf + rank + 1)
                by_id.setdefault(item["id"], item)
        ranked = sorted(scores, key=scores.get, reverse=True)
        if self.rerank and ranked:
            ce = self._cross_encoder().predict([[query, by_id[i]["content"]] for i in ranked])
            ranked = [i for i, _ in sorted(zip(ranked, ce), key=lambda x: x[1], reverse=True)]
        return [by_id[i] for i in ranked[:k]]


def build_configs() -> dict:
    from app.hybrid_retriever import HybridRetriever

    Ablation._bm25 = None  # the index is per run (a fresh isolated collection)
    hr = HybridRetriever()
    return {
        SHIPPED: hr,  # the real production code path, not a re-implementation
        "BM25": Ablation(hr, dense=False, sparse=True, rerank=False),
        "Hybrid (RRF)": Ablation(hr, dense=True, sparse=True, rerank=False),
        "Dense + Rerank": Ablation(hr, dense=True, sparse=False, rerank=True),
        "Hybrid + Rerank": Ablation(hr, dense=True, sparse=True, rerank=True),
    }


# ── Scoring ──────────────────────────────────────────────────────────────────


def ranked_doc_ids(chunks: list[dict]) -> list[str]:
    """Chunk ranking → document ranking (first occurrence wins)."""
    return list(dict.fromkeys(c["metadata"]["doc_id"] for c in chunks))


def score_retrieval(retriever, cases: list[dict], k: int) -> dict:
    from app.vectorstore import _embed_cache

    per_case, latencies = [], []
    for case in cases:
        relevant = set(case["ground_truth_doc_ids"])
        if not relevant:
            continue  # unanswerable: scored by the abstention check instead
        # Every config pays for its own query embedding, as a fresh query does;
        # otherwise whichever config runs first subsidises the rest.
        _embed_cache.clear()
        started = time.perf_counter()
        docs = ranked_doc_ids(retriever.retrieve(case["question"], k=k))
        latencies.append((time.perf_counter() - started) * 1000)
        per_case.append(
            {
                "case_id": case.get("case_id"),
                "retrieved": docs,
                "hit@1": calculate_hit_rate(relevant, docs, 1),
                "recall@3": calculate_recall_at_k(relevant, docs, 3),
                f"recall@{k}": calculate_recall_at_k(relevant, docs, k),
                "mrr": calculate_mrr(relevant, docs, k),
            }
        )
    metric_names = ["hit@1", "recall@3", f"recall@{k}", "mrr"]
    summary = {m: statistics.fmean(c[m] for c in per_case) for m in metric_names}
    summary["latency_ms_p50"] = statistics.median(latencies)
    summary["cases"] = len(per_case)
    return {"summary": summary, "per_case": per_case}


def paired(results: dict, baseline: str, metric: str) -> dict[str, str]:
    """Per-question wins/ties/losses of each config against the baseline."""
    base = {c["case_id"]: c[metric] for c in results[baseline]["per_case"]}
    out = {}
    for name, res in results.items():
        if name == baseline:
            continue
        diffs = [c[metric] - base[c["case_id"]] for c in res["per_case"]]
        wins = sum(d > 1e-9 for d in diffs)
        losses = sum(d < -1e-9 for d in diffs)
        out[name] = f"{wins}W / {len(diffs) - wins - losses}T / {losses}L"
    return out


def score_answers(cases: list[dict], k: int) -> dict:
    """Run the shipped pipeline end-to-end (calls the configured LLM)."""
    from app.chain import ask

    rows = []
    for case in cases:
        response = ask(case["question"], k=k)
        answerable = bool(case["ground_truth_doc_ids"])
        rows.append(
            {
                "case_id": case.get("case_id"),
                "answerable": answerable,
                "has_answer": response.has_answer,
                "keyword_coverage": calculate_keyword_coverage(
                    response.answer, case["ground_truth_answer"]
                )
                if answerable
                else None,
                "answer": response.answer,
            }
        )
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    return {
        "summary": {
            "keyword_coverage": statistics.fmean(r["keyword_coverage"] for r in answerable),
            "answered_when_answerable": f"{sum(r['has_answer'] for r in answerable)}/{len(answerable)}",
            "abstained_when_unanswerable": f"{sum(not r['has_answer'] for r in unanswerable)}/{len(unanswerable)}",
        },
        "per_case": rows,
    }


def measure_ttft(question: str, k: int, runs: int) -> dict:
    """Time from request to first streamed token, over *runs* calls."""
    import asyncio

    from app.chain import ask_stream
    from evals.metrics import calculate_ttft

    samples = [asyncio.run(calculate_ttft(ask_stream, question, k=k)) for _ in range(runs)]
    return {"runs": runs, "median": statistics.median(samples), "min": min(samples)}


# ── Reporting ────────────────────────────────────────────────────────────────


def markdown_table(results: dict, k: int) -> str:
    vs = paired(results, SHIPPED, f"recall@{k}")
    lines = [
        f"| Configuration | Hit@1 | Recall@3 | Recall@{k} | MRR | vs shipped (Recall@{k}) | p50 ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, res in results.items():
        s = res["summary"]
        label = f"**{name}** (shipped)" if name == SHIPPED else name
        lines.append(
            f"| {label} | {s['hit@1']:.3f} | {s['recall@3']:.3f} | {s[f'recall@{k}']:.3f} "
            f"| {s['mrr']:.3f} | {vs.get(name, '—')} | {s['latency_ms_p50']:.0f} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--answers",
        action="store_true",
        help="Also score LLM answers (shipped config; uses API quota)",
    )
    parser.add_argument(
        "--json", action="store_true", dest="as_json", help="Print JSON instead of a table"
    )
    parser.add_argument("--out", type=Path, help="Write full per-case results as JSON")
    parser.add_argument("--fail-under", type=float, help="Exit 1 if shipped Recall@k is lower")
    parser.add_argument(
        "--ttft", type=int, metavar="RUNS", help="Also measure streaming time-to-first-token"
    )
    args = parser.parse_args()
    if args.k < 3:
        parser.error("--k must be at least 3")

    try:
        cases, corpus = load_cases(args.dataset), load_json(args.corpus)
        check_no_leakage(corpus, cases)
        build_isolated_index(corpus)
        results = {name: score_retrieval(r, cases, args.k) for name, r in build_configs().items()}
        report = {
            "corpus_docs": len(corpus),
            "answerable_cases": results[SHIPPED]["summary"]["cases"],
            "unanswerable_cases": sum(not c["ground_truth_doc_ids"] for c in cases),
            "k": args.k,
            "retrieval": results,
        }
        if args.answers:
            report["answers"] = score_answers(cases, args.k)
        if args.ttft:
            report["ttft_ms"] = measure_ttft(cases[0]["question"], args.k, args.ttft)
    except Exception as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 2

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.as_json:
        print(json.dumps({n: r["summary"] for n, r in results.items()}, indent=2))
    else:
        print(
            f"\nCorpus: {report['corpus_docs']} docs · {report['answerable_cases']} answerable "
            f"questions (+{report['unanswerable_cases']} unanswerable, scored separately) · k={args.k}\n"
        )
        print(markdown_table(results, args.k))
        if args.answers:
            print("\nAnswer quality (shipped config):")
            for name, value in report["answers"]["summary"].items():
                print(
                    f"  {name:30} {value:.3f}"
                    if isinstance(value, float)
                    else f"  {name:30} {value}"
                )
        if args.ttft:
            t = report["ttft_ms"]
            print(f"\nTTFT over {t['runs']} runs: median {t['median']:.0f} ms (min {t['min']:.0f})")

    if args.fail_under is not None:
        shipped = results[SHIPPED]["summary"][f"recall@{args.k}"]
        if shipped < args.fail_under:
            print(f"Quality gate failed: {shipped:.3f} < {args.fail_under:.3f}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
