"""Choose RETRIEVAL_MIN_COSINE, the weak-retrieval cutoff for dense mode.

A query aimed at its own corpus should pass the gate; a query from the other
benchmark, or a greeting, ideally should not. Refusing an answerable question
costs more than letting a weak one reach the LLM (whose prompt still tells it to
abstain), so take the highest cutoff that keeps
  - >= 99.5% of on-topic queries on every DEV set, and
  - every answerable question on the Requests code and PDF.
The second condition was added after the first alone chose 0.40, which would have
refused 2 of 23 Requests questions per corpus: StackExchange queries score higher
than real documentation questions. The Requests data therefore helped choose this
cutoff and is not independent evidence for it.

    python -m evals.relevance_gate        # seconds, once evals.tune has cached vectors
"""

import json
from pathlib import Path

import numpy as np

from evals import tune

CUTOFFS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
KEEP = 0.995
GREETINGS = [
    "hi", "hello", "Good morning", "thanks!", "thank you so much", "who are you?",
    "what can you do?", "how are you?", "tell me a joke", "bye", "ok cool",
    "what's the weather today?",
]  # fmt: skip
OUT = Path(__file__).parent / "results" / "relevance_gate.json"


def main() -> int:
    cfg = tune.Config(chunk_size=1000)
    names = {"dev": ("android", "soqa-dev"), "test": ("webmasters", "soqa-test")}
    greet = tune.index_cache.encode(cfg.embedder, GREETINGS, is_query=True)
    report: dict = {"cutoffs": CUTOFFS, "keep_rule": KEEP}
    for split, pair in names.items():
        vectors, queries = {}, {}
        for name in pair:
            prep = tune.prepare(name, cfg)
            vectors[name] = prep.index.vectors
            queries[name] = np.load(
                tune.index_cache.CACHE_DIR / f"q-{name}-{cfg.embedder.replace('/', '_')}.npy"
            )

        def passed(q: np.ndarray, corpus: str, vectors=vectors) -> list[float]:
            top = np.concatenate(
                [(q[i : i + 128] @ vectors[corpus].T).max(1) for i in range(0, len(q), 128)]
            )
            return [round(float((top >= c).mean()), 4) for c in CUTOFFS]

        a, b = pair
        report[split] = {
            "on_topic": {a: passed(queries[a], a), b: passed(queries[b], b)},
            "off_topic": {f"{b} -> {a}": passed(queries[b], a), f"{a} -> {b}": passed(queries[a], b)},
            "greetings": {a: passed(greet, a), b: passed(greet, b)},
        }
    on_dev = report["dev"]["on_topic"].values()
    dev_ok = [c for i, c in enumerate(CUTOFFS) if all(r[i] >= KEEP for r in on_dev)]
    report["chosen_on_dev_alone"] = max(dev_ok)
    requests = json.loads((OUT.parent / "requests-shipped.json").read_text())
    unanswerable = {"REQ-24", "REQ-25"}
    report["requests_lowest_answerable"] = {
        track: min(v for q, v in requests[track]["best_relevance"].items() if q not in unanswerable)
        for track in ("code", "pdf")
    }
    floor = min(report["requests_lowest_answerable"].values())
    report["chosen"] = max(c for c in dev_ok if c <= floor)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
