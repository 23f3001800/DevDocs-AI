"""Choose every retrieval hyperparameter on DEV data, then report once on TEST.

    python -m evals.tune --stage all          # dev sweep → evals/results/tuning.json
    python -m evals.tune --test               # frozen configs on the held-out test sets

Protocol (fixed before any result was seen)
-------------------------------------------
* Tuning data: CQADupStack-android + StackOverflowQA train-query sample (DEV).
  The test sets (CQADupStack-webmasters, StackOverflowQA test queries, the
  in-repo fixture) are never touched while tuning.
* Primary metric: nDCG@10 over documents, pooled across all dev queries.
  Secondary: Hit@5 — did the 5 chunks the LLM receives contain a relevant doc.
* Stages are run in order; each starts from the previous stage's winner.
* Decision rule: a candidate replaces the incumbent only if the paired-bootstrap
  95% CI of its pooled nDCG@10 gain is entirely above zero. Otherwise the
  simpler/faster incumbent stays. Grid winners are then confirmed on TEST,
  because picking the best of many on dev is optimistic by construction.
* Latency budget: the reranker must add < 1 s per query (p50, this CPU).
"""

import argparse
import json
import pickle
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from evals import corpora, index_cache
from evals.metrics import calculate_hit_rate, calculate_ndcg_at_k, paired_bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals" / "results"
DEPTH = 100  # how deep each branch's ranking is kept for fusion sweeps
LATENCY_BUDGET_MS = 1000


@dataclass(frozen=True)
class Config:
    embedder: str = "all-MiniLM-L6-v2"
    chunk_size: int = 600
    dense: bool = True
    sparse: bool = True
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    stopwords: bool = False
    stem: bool = False
    split_identifiers: bool = False
    rrf_k: int = 60
    dense_weight: float = 1.0  # sparse weight is 1.0
    initial_k: int = 20
    rerank: str = "ce"  # none | ce | ce+rrf (CE rank fused with retrieval rank)
    reranker: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def label(self, *fields: str) -> str:
        return ", ".join(f"{f}={getattr(self, f)}" for f in fields)


# The configuration that shipped before this work (README "before" column).
BASELINE = Config()


@dataclass
class Prepared:
    bench: corpora.Benchmark
    qids: list[str]
    index: index_cache.ChunkIndex
    dense_top: np.ndarray
    bm25_cache: dict = field(default_factory=dict)
    ce_scores: dict = field(default_factory=dict)
    ce_ms_per_pair: list = field(default_factory=list)


_benchmarks: dict[str, corpora.Benchmark] = {}
_prepared: dict[tuple, Prepared] = {}
_models: dict[str, object] = {}


def _model(name: str):
    if name not in _models:
        from sentence_transformers import CrossEncoder, SentenceTransformer

        _models[name] = CrossEncoder(name) if "cross-encoder" in name else SentenceTransformer(name)
    return _models[name]


def prepare(bench_name: str, cfg: Config) -> Prepared:
    key = (bench_name, cfg.embedder, cfg.chunk_size)
    if key in _prepared:
        return _prepared[key]
    bench = _benchmarks.setdefault(bench_name, corpora.load(bench_name))
    index = index_cache.build(bench.corpus_key, bench.corpus, cfg.embedder, cfg.chunk_size)
    qids = sorted(bench.qrels)
    qpath = index_cache.CACHE_DIR / f"q-{bench_name}-{cfg.embedder.replace('/', '_')}.npy"
    if qpath.exists():
        qvecs = np.load(qpath)
    else:
        qvecs = index_cache.encode(
            cfg.embedder,
            [bench.queries[q] for q in qids],
            is_query=True,
            model=_model(cfg.embedder),
        )
        np.save(qpath, qvecs)
    dense_top = np.concatenate(
        [index.search(qvecs[i : i + 256], DEPTH) for i in range(0, len(qids), 256)]
    )
    prep = Prepared(bench, qids, index, dense_top)
    ce_path = _ce_path(bench_name, cfg)
    if ce_path.exists():
        prep.ce_scores = pickle.loads(ce_path.read_bytes())
    _prepared[key] = prep
    return prep


def _ce_path(bench_name: str, cfg: Config) -> Path:
    # Chunking depends only on chunk size, so CE scores are shared across embedders.
    return (
        index_cache.CACHE_DIR
        / f"ce-{bench_name}-{cfg.chunk_size}-{cfg.reranker.replace('/', '_')}.pkl"
    )


def bm25_top(prep: Prepared, cfg: Config) -> tuple[np.ndarray, float]:
    from app.bm25_retriever import BM25Retriever

    key = (cfg.bm25_k1, cfg.bm25_b, cfg.stopwords, cfg.stem, cfg.split_identifiers)
    if key not in prep.bm25_cache:
        bm25 = BM25Retriever(
            k1=cfg.bm25_k1,
            b=cfg.bm25_b,
            stopwords=cfg.stopwords,
            stem=cfg.stem,
            split_identifiers=cfg.split_identifiers,
        )
        bm25.build_index(prep.index.texts, [{}] * len(prep.index.texts))
        tops, times = [], []
        for qid in prep.qids:
            t = time.perf_counter()
            scores = bm25.get_scores(prep.bench.queries[qid])
            top = np.argpartition(-scores, DEPTH)[:DEPTH]
            tops.append(top[np.argsort(-scores[top], kind="stable")])
            times.append((time.perf_counter() - t) * 1000)
        prep.bm25_cache[key] = (np.array(tops), statistics.median(times))
    return prep.bm25_cache[key]


def _ce(prep: Prepared, cfg: Config, qi: int, pool: list[int]) -> list[float]:
    qid = prep.qids[qi]
    missing = [c for c in pool if (qid, c) not in prep.ce_scores]
    if missing:
        t = time.perf_counter()
        query = prep.bench.queries[qid]
        scores = _model(cfg.reranker).predict(
            [[query, prep.index.texts[c]] for c in missing], batch_size=64, show_progress_bar=False
        )
        prep.ce_ms_per_pair.append((time.perf_counter() - t) * 1000 / len(missing))
        prep.ce_scores.update({(qid, c): float(s) for c, s in zip(missing, scores)})
    return [prep.ce_scores[(qid, c)] for c in pool]


def _rrf(lists: list[list[int]], weights: list[float], k_rrf: int) -> list[int]:
    scores: dict[int, float] = defaultdict(float)
    for ranked, weight in zip(lists, weights):
        for rank, c in enumerate(ranked):
            scores[c] += weight / (k_rrf + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def rank_chunks(prep: Prepared, cfg: Config, qi: int) -> list[int]:
    lists, weights = [], []
    if cfg.dense:
        lists.append(list(prep.dense_top[qi][: cfg.initial_k]))
        weights.append(cfg.dense_weight)
    if cfg.sparse:
        lists.append(list(bm25_top(prep, cfg)[0][qi][: cfg.initial_k]))
        weights.append(1.0)
    fused = _rrf(lists, weights, cfg.rrf_k) if len(lists) > 1 else lists[0]
    if cfg.rerank == "none":
        return fused
    ce = _ce(prep, cfg, qi, fused)
    by_ce = [c for _, c in sorted(zip(ce, fused), key=lambda x: -x[0])]
    if cfg.rerank == "ce":
        return by_ce
    return _rrf([by_ce, fused], [1.0, 1.0], cfg.rrf_k)  # "ce+rrf"


def evaluate(bench_name: str, cfg: Config) -> dict:
    prep = prepare(bench_name, cfg)
    ndcg, hit5, pools = [], [], []
    n_before = len(prep.ce_scores)
    for qi, qid in enumerate(prep.qids):
        chunks = rank_chunks(prep, cfg, qi)
        pools.append(len(chunks))
        if cfg.rerank != "none" and (qi + 1) % 100 == 0 and len(prep.ce_scores) > n_before:
            # Checkpoint: CE scoring is the slow part (minutes per 100 queries on
            # CPU), so an interrupted run resumes instead of starting over.
            _ce_path(bench_name, cfg).write_bytes(pickle.dumps(prep.ce_scores))
            n_before = len(prep.ce_scores)
            print(
                f"    {bench_name} {cfg.rerank}: {qi + 1}/{len(prep.qids)} queries",
                file=sys.stderr,
                flush=True,
            )
        # Same as the app's retriever with k=10 chunks: docs from the top-10 chunks.
        docs = list(dict.fromkeys(prep.index.doc_ids[c] for c in chunks[:10]))
        top5_docs = list(dict.fromkeys(prep.index.doc_ids[c] for c in chunks[:5]))
        relevant = prep.bench.qrels[qid]
        ndcg.append(calculate_ndcg_at_k(relevant, docs, 10))
        hit5.append(calculate_hit_rate(relevant, top5_docs, 5))
    out = {"ndcg@10": ndcg, "hit@5": hit5}
    if cfg.sparse:
        out["bm25_ms_p50"] = bm25_top(prep, cfg)[1]
    if cfg.rerank != "none" and prep.ce_ms_per_pair:
        out["rerank_ms_est"] = statistics.median(prep.ce_ms_per_pair) * statistics.median(pools)
    return out


def score(cfg: Config, benches: tuple[str, ...]) -> dict:
    per = {b: evaluate(b, cfg) for b in benches}
    pooled = [x for b in benches for x in per[b]["ndcg@10"]]
    return {
        "per": per,
        "pooled": pooled,
        "summary": {
            **{f"{b} nDCG@10": statistics.fmean(per[b]["ndcg@10"]) for b in benches},
            **{f"{b} Hit@5": statistics.fmean(per[b]["hit@5"]) for b in benches},
            "pooled nDCG@10": statistics.fmean(pooled),
            **{k: v for b in benches for k, v in per[b].items() if k.endswith("_est")},
        },
    }


def save_ce_caches(cfg: Config) -> None:
    for (bench_name, _e, cs), prep in _prepared.items():
        if cs == cfg.chunk_size and prep.ce_scores:
            _ce_path(bench_name, cfg).write_bytes(pickle.dumps(prep.ce_scores))


# ── Stages ───────────────────────────────────────────────────────────────────


def _choose(
    stage: str, incumbent: Config, candidates: list[Config], fields: tuple, log: list
) -> Config:
    """Score candidates, pick the best by pooled nDCG, adopt only if CI > 0."""
    inc = score(incumbent, corpora.DEV)
    rows = [{"config": incumbent.label(*fields), "role": "incumbent", **inc["summary"]}]
    best, best_res = incumbent, inc
    for cand in candidates:
        if cand == incumbent:
            continue
        res = score(cand, corpora.DEV)
        mean, lo, hi = paired_bootstrap_ci(res["pooled"], inc["pooled"])
        rows.append(
            {
                "config": cand.label(*fields),
                "role": "candidate",
                **res["summary"],
                "delta": [mean, lo, hi],
            }
        )
        if statistics.fmean(res["pooled"]) > statistics.fmean(best_res["pooled"]):
            best, best_res = cand, res
        print(
            f"  [{stage}] {cand.label(*fields)}: {res['summary']['pooled nDCG@10']:.4f} Δ={mean:+.4f} [{lo:+.4f},{hi:+.4f}]",
            file=sys.stderr,
            flush=True,
        )
    adopted = incumbent
    if best != incumbent:
        mean, lo, hi = paired_bootstrap_ci(best_res["pooled"], inc["pooled"])
        if lo > 0:
            adopted = best
    log.append({"stage": stage, "fields": fields, "rows": rows, "adopted": adopted.label(*fields)})
    print(f"[{stage}] adopted: {adopted.label(*fields)}", file=sys.stderr, flush=True)
    return adopted


def run_stages(log: list) -> Config:
    cfg = replace(BASELINE, sparse=False, rerank="none")  # stages 1-2 judge the dense model alone

    cfg = _choose(
        "1 embedder", cfg, [replace(cfg, embedder="BAAI/bge-small-en-v1.5")], ("embedder",), log
    )
    cfg = _choose("2 chunk size", cfg, [replace(cfg, chunk_size=1000)], ("chunk_size",), log)

    sparse_only = replace(cfg, dense=False, sparse=True, rerank="none")
    steps = [
        replace(sparse_only, stopwords=True),
        replace(sparse_only, stopwords=True, stem=True),
        replace(sparse_only, stopwords=True, stem=True, split_identifiers=True),
    ]
    tok_fields = ("stopwords", "stem", "split_identifiers")
    best_tok = sparse_only
    for i, cand in enumerate(steps):  # cumulative ablation, one feature at a time
        best_tok = _choose(f"3{'abc'[i]} BM25 tokenizer", best_tok, [cand], tok_fields, log)
    grid = [replace(best_tok, bm25_k1=k1, bm25_b=b) for k1 in (0.9, 1.2, 1.5) for b in (0.4, 0.75)]
    best_tok = _choose("3d BM25 k1/b", best_tok, grid, ("bm25_k1", "bm25_b"), log)

    hybrid = replace(best_tok, dense=True, sparse=True)
    dense_only = replace(hybrid, sparse=False)
    fusion_grid = [
        replace(hybrid, rrf_k=k, dense_weight=w, initial_k=d)
        for k in (10, 30, 60)
        for w in (1.0, 1.5, 2.0)
        for d in (20, 50)
    ]
    fused = _choose(
        "4a fusion grid", hybrid, fusion_grid, ("rrf_k", "dense_weight", "initial_k"), log
    )
    # The headline question: does adding BM25 beat dense alone?
    retrieval = _choose("4b hybrid vs dense", dense_only, [fused], ("dense", "sparse"), log)

    rerank = [replace(retrieval, rerank="ce"), replace(retrieval, rerank="ce+rrf")]
    final = _choose("5 reranking", retrieval, rerank, ("rerank",), log)
    save_ce_caches(final)
    return final


def _adopted(stages: list, name: str) -> dict:
    """Parse a stage's adopted label ("rrf_k=10, dense_weight=2.0") back into fields."""
    label = next(s["adopted"] for s in stages if s["stage"] == name)
    types = {f: type(getattr(BASELINE, f)) for f in BASELINE.__dict__}
    out = {}
    for pair in label.split(", "):
        key, val = pair.split("=", 1)
        out[key] = (val == "True") if types[key] is bool else types[key](val)
    return out


def run_test(final: Config, stages: list) -> dict:
    """Score the frozen configs once on the held-out TEST sets."""
    # The hybrid contender gets its own best fusion settings from dev (stage 4a),
    # so "dense vs hybrid" on test compares dense against the strongest hybrid.
    tuned_fusion = _adopted(stages, "4a fusion grid")
    contenders = {
        "Before (shipped)": BASELINE,
        "Dense only": replace(final, sparse=False, rerank="none"),
        "Dense + rerank": replace(
            final, sparse=False, rerank=final.rerank if final.rerank != "none" else "ce"
        ),
        "Hybrid (tuned BM25 + fusion)": replace(
            final, dense=True, sparse=True, rerank="none", **tuned_fusion
        ),
        "After (tuned)": final,
    }
    out = {}
    base = score(BASELINE, corpora.TEST)
    for name, cfg in contenders.items():
        res = base if cfg == BASELINE else score(cfg, corpora.TEST)
        row = dict(res["summary"])
        if cfg != BASELINE:
            for b in corpora.TEST:
                row[f"{b} Δ"] = paired_bootstrap_ci(
                    res["per"][b]["ndcg@10"], base["per"][b]["ndcg@10"]
                )
        out[name] = {"config": cfg.__dict__, "summary": row}
        print(f"  [test] {name}: {row}", file=sys.stderr, flush=True)
    for cfg in contenders.values():
        save_ce_caches(cfg)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--test", action="store_true", help="Evaluate the frozen tuned config on TEST"
    )
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "tuning.json"
    if args.test:
        tuned = json.loads(path.read_text())
        final = Config(**tuned["final"])
        report = run_test(final, tuned["stages"])
        (RESULTS / "test.json").write_text(json.dumps(report, indent=2) + "\n")
        return 0
    log: list = []
    final = run_stages(log)
    path.write_text(json.dumps({"stages": log, "final": final.__dict__}, indent=2) + "\n")
    print(json.dumps(final.__dict__, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
