"""Small, dependency-free metrics used by the offline evaluation runner."""

import re
from collections.abc import Iterable, Sequence


def _unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


def calculate_recall_at_k(
    relevant_ids: set[str], retrieved_ids: Sequence[str], k: int = 3
) -> float:
    """Return the fraction of relevant documents found in the first *k* results."""
    if not relevant_ids or k <= 0:
        return 0.0
    hits = set(_unique(retrieved_ids[:k])) & relevant_ids
    return len(hits) / len(relevant_ids)


def calculate_precision_at_k(
    relevant_ids: set[str], retrieved_ids: Sequence[str], k: int = 3
) -> float:
    """Return document-level precision at the requested cutoff.

    Duplicate chunks from one document must not improve precision, and the
    denominator must remain the requested cutoff.  The previous implementation
    divided by the number of unique results, which made a five-result run look
    artificially precise whenever several chunks came from the same document.
    """
    top_k = _unique(retrieved_ids[:k]) if k > 0 else []
    return sum(doc_id in relevant_ids for doc_id in top_k) / k if top_k else 0.0


def calculate_mrr(relevant_ids: set[str], retrieved_ids: Sequence[str], k: int = 5) -> float:
    """Return reciprocal rank of the first relevant result, or zero."""
    if k <= 0:
        return 0.0
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def calculate_hit_rate(relevant_ids: set[str], retrieved_ids: Sequence[str], k: int = 3) -> float:
    """Return one when any relevant result appears in the first *k* results."""
    return float(bool(set(retrieved_ids[:k]) & relevant_ids)) if k > 0 else 0.0


def calculate_keyword_coverage(answer: str, ground_truth: str) -> float:
    """Approximate answer correctness without requiring a paid LLM judge."""
    stop_words = {
        "a",
        "an",
        "and",
        "are",
        "at",
        "be",
        "can",
        "do",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "to",
        "under",
        "within",
        "you",
    }
    expected = {
        word
        for word in re.findall(r"[a-z0-9]+", ground_truth.lower())
        if len(word) > 2 and word not in stop_words
    }
    if not expected:
        return 1.0 if answer.strip() else 0.0
    actual = set(re.findall(r"[a-z0-9]+", answer.lower()))
    return len(expected & actual) / len(expected)


def calculate_citation_coverage(
    answer: str, sources: Sequence[str], has_answer: bool | None = None
) -> float:
    """Return one when citation behavior matches answerability.

    An abstention normally contains explanatory text, so ``bool(answer)`` is
    not enough to distinguish it from a supported answer. Callers with a
    structured ``has_answer`` value should pass it explicitly.
    """
    has_answer = bool(answer.strip()) if has_answer is None else has_answer
    has_sources = len(sources) > 0
    if has_answer:
        return 1.0 if has_sources else 0.0
    else:
        return 1.0 if not has_sources else 0.0


async def calculate_ttft(ask_stream_fn, question: str, k: int = 5) -> float:
    """Measure time-to-first-token (ms) for a streaming query.

    *ask_stream_fn* must be an async generator that yields ``(event, data)``
    tuples (the signature of ``app.chain.ask_stream``).
    """
    import time

    t0 = time.perf_counter()
    async for event, _data in ask_stream_fn(question, k=k):
        if event == "token":
            return (time.perf_counter() - t0) * 1000
    # Stream ended without a token — return total elapsed time.
    return (time.perf_counter() - t0) * 1000


def calculate_ndcg_at_k(relevant_ids: set[str], retrieved_ids: Sequence[str], k: int = 10) -> float:
    """Binary-relevance nDCG@k — the standard BEIR/MTEB headline metric."""
    import math

    if not relevant_ids or k <= 0:
        return 0.0
    top_k = _unique(retrieved_ids)[:k]
    dcg = sum(
        1 / math.log2(rank + 2) for rank, doc_id in enumerate(top_k) if doc_id in relevant_ids
    )
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(relevant_ids), k)))
    return dcg / ideal


def paired_bootstrap_ci(
    a: Sequence[float], b: Sequence[float], n: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean paired difference a-b and its 95% bootstrap confidence interval."""
    import random
    import statistics

    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return statistics.fmean(diffs), means[int(0.025 * n)], means[int(0.975 * n) - 1]
