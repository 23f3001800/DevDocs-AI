"""Guards that keep the evaluation honest. They run in CI without models or an LLM."""

import json
from pathlib import Path

import pytest

from evals.metrics import calculate_ndcg_at_k
from evals.run_evals import check_no_leakage, load_cases, ranked_doc_ids

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def corpus():
    return json.loads((DATA / "eval_corpus.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cases():
    return load_cases(DATA / "eval_dataset_25.json")


def test_committed_corpus_is_leak_free(corpus, cases):
    assert len(corpus) == 13
    check_no_leakage(corpus, cases)  # raises on any problem


def test_every_ground_truth_doc_exists(corpus, cases):
    ids = {doc["doc_id"] for doc in corpus}
    assert all(set(case["ground_truth_doc_ids"]) <= ids for case in cases)


def test_answer_key_in_corpus_is_rejected(corpus, cases):
    leaked = corpus + [
        {
            "doc_id": "answer_key",
            "text": f"Question: {cases[0]['question']}\nExpected docs: ['doc_embeddings_03']",
        }
    ]
    with pytest.raises(ValueError, match="leakage"):
        check_no_leakage(leaked, cases)


def test_relevance_comes_from_metadata_not_text():
    # A chunk that merely *mentions* a doc id must not count as that doc.
    chunks = [
        {"content": "see doc_fusion_06", "metadata": {"doc_id": "doc_api_08"}},
        {"content": "...", "metadata": {"doc_id": "doc_api_08"}},
        {"content": "...", "metadata": {"doc_id": "doc_fusion_06"}},
    ]
    assert ranked_doc_ids(chunks) == ["doc_api_08", "doc_fusion_06"]


def test_ndcg():
    assert calculate_ndcg_at_k({"a"}, ["a", "b"], 10) == 1.0
    assert calculate_ndcg_at_k({"a"}, ["b", "a"], 10) == pytest.approx(1 / 1.5849625, rel=1e-6)
    assert calculate_ndcg_at_k({"a"}, ["b", "c"], 10) == 0.0
    assert calculate_ndcg_at_k(set(), ["a"], 10) == 0.0
