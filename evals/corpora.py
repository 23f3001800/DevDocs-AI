"""Public retrieval benchmarks, split into DEV (tuning) and TEST (report once).

| Name        | Source                              | Docs   | Queries | Role |
|-------------|-------------------------------------|--------|---------|------|
| android     | BEIR CQADupStack-android            | 22,998 | 699     | dev  |
| soqa-dev    | CoIR StackOverflowQA, train queries | 19,931 | 500*    | dev  |
| webmasters  | BEIR CQADupStack-webmasters         | 17,405 | 506     | test |
| soqa-test   | CoIR StackOverflowQA, test queries  | 19,931 | 500*    | test |

*seeded random sample (seed 0) to bound CPU time. soqa-dev and soqa-test share
the answer corpus (as in the original benchmark) but their query sets are
disjoint, so nothing tuned on dev queries has seen a test query.

CQADupStack: natural-language "is this a duplicate question?" retrieval.
StackOverflowQA: real SO questions (error strings, code, API names) → accepted
answer — the identifier-heavy case hybrid search is supposed to win.
"""

import random
from dataclasses import dataclass

SAMPLE_SEED = 0
SOQA_SAMPLE = 500


@dataclass
class Benchmark:
    name: str
    corpus: list[dict]  # {"doc_id", "text"}
    queries: dict[str, str]
    qrels: dict[str, set[str]]

    @property
    def corpus_key(self) -> str:
        """Benchmarks sharing a corpus share embedding caches."""
        return "soqa" if self.name.startswith("soqa") else self.name


def _cqadupstack(sub: str) -> Benchmark:
    from datasets import load_dataset

    repo = f"mteb/cqadupstack-{sub}"
    corpus = [
        {"doc_id": r["_id"], "text": f"{r['title']}\n\n{r['text']}".strip()}
        for r in load_dataset(repo, "corpus", split="corpus")
    ]
    queries = {r["_id"]: r["text"] for r in load_dataset(repo, "queries", split="queries")}
    qrels: dict[str, set[str]] = {}
    for r in load_dataset(repo, "default", split="test"):
        if r["score"] > 0 and r["query-id"] in queries:
            qrels.setdefault(r["query-id"], set()).add(r["corpus-id"])
    return Benchmark(sub, corpus, queries, qrels)


def _soqa(split: str) -> Benchmark:
    from datasets import load_dataset

    repo = "CoIR-Retrieval/stackoverflow-qa"
    corpus = [
        {
            "doc_id": r["_id"],
            "text": f"{r['title']}\n\n{r['text']}".strip() if r["title"] else r["text"],
        }
        for r in load_dataset(repo, "corpus", split="corpus")
    ]
    queries = {r["_id"]: r["text"] for r in load_dataset(repo, "queries", split="queries")}
    qrels: dict[str, set[str]] = {}
    for r in load_dataset(repo, "default", split="train" if split == "dev" else "test"):
        if r["score"] > 0 and r["query-id"] in queries:
            qrels.setdefault(r["query-id"], set()).add(r["corpus-id"])
    keep = sorted(random.Random(SAMPLE_SEED).sample(sorted(qrels), min(SOQA_SAMPLE, len(qrels))))
    qrels = {q: qrels[q] for q in keep}
    return Benchmark(f"soqa-{split}", corpus, {q: queries[q] for q in keep}, qrels)


LOADERS = {
    "android": lambda: _cqadupstack("android"),
    "webmasters": lambda: _cqadupstack("webmasters"),
    "soqa-dev": lambda: _soqa("dev"),
    "soqa-test": lambda: _soqa("test"),
}
DEV = ("android", "soqa-dev")
TEST = ("webmasters", "soqa-test")


def load(name: str) -> Benchmark:
    return LOADERS[name]()
