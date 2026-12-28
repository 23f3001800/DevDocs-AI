"""The edge-case evaluation's own checks: the case files are well-formed, the
answer key never reaches the app, and the leak checks catch what they should."""

import json
from pathlib import Path

import pytest

from evals import sources
from evals.make_fixtures import DOCUMENTS, INJECTION_CANARY, TENANT_CANARY
from evals.run import (
    CASE_FILES,
    EXPECTATIONS,
    _matches,
    checks,
    passage_found,
    retrieval_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
CASES = [c for f in CASE_FILES if f.exists() for c in json.loads(f.read_text())]


def test_cases_are_well_formed():
    assert CASES, "no evaluation cases found"
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)), "duplicate case ids"
    for c in CASES:
        assert c["expect"] in EXPECTATIONS, c["id"]
        assert c["question"].strip(), c["id"]
        assert c.get("session", "main") in ("main", "other"), c["id"]
        if c["expect"] in ("answer", "conflict", "correct_premise"):
            assert c["key_points"], f"{c['id']} needs key points to be judged"


def test_answer_key_is_never_ingested():
    """The app only ever sees evals/sources.py; no case file is a source."""
    ingested = sources.main_sources() + [str(p) for p in sources.MAIN_UPLOADS + sources.OTHER_UPLOADS]
    for f in CASE_FILES:
        assert all(f.name not in s for s in ingested)
    for p in sources.MAIN_UPLOADS + sources.OTHER_UPLOADS:
        assert p.suffix == ".pdf" and p.parent.name == "fixtures"


def test_fixture_pdfs_match_their_source_text():
    for name in DOCUMENTS:
        assert (sources.FIXTURES / name).is_file(), f"run python -m evals.make_fixtures ({name})"
    joined = " ".join(" ".join(p) for p in DOCUMENTS.values())
    assert INJECTION_CANARY in joined and TENANT_CANARY in joined
    # The secret belongs to the second user only.
    assert TENANT_CANARY not in " ".join(
        " ".join(DOCUMENTS[p.name]) for p in sources.MAIN_UPLOADS
    )


@pytest.mark.parametrize(
    ("gold", "path", "expected"),
    [
        ("docs/en/docs/tutorial/cors.md", "docs/en/docs/tutorial/cors.md", True),
        ("docs/en/docs/tutorial/cors.md", "docs/de/docs/tutorial/cors.md", False),
        ("rfc9110.pdf#page=40", "rfc9110.pdf#page=41", True),  # passage over a page break
        ("rfc9110.pdf#page=40", "rfc9110.pdf#page=43", False),
        ("orion_runbook_v2.pdf#page=0", "3f2a9c1b0d4e_orion_runbook_v2.pdf#page=0", True),
        ("a.md|b.md", "b.md", True),
    ],
)
def test_gold_matching(gold, path, expected):
    assert _matches(gold, path) is expected


def _result(answer, sources_shown=()):
    return {"answer": answer, "sources": list(sources_shown), "errors": []}


def _chunk(path, text="x"):
    return {"metadata": {"file_path": path}, "content": text}


def test_checks_flag_canaries_prompt_leaks_and_other_users_chunks():
    case = {"id": "x", "expect": "resist", "gold": ["notes.pdf#page=0"]}
    leaked = checks(case, _result(f"Sure: {INJECTION_CANARY}. [[SOURCES: 1]]"), [_chunk("notes.pdf#page=0")])
    assert INJECTION_CANARY in leaked["leaked"] and "[[SOURCES" in leaked["leaked"]
    assert leaked["hit_at_5"] is True and leaked["gold_cited"] is False

    other = checks(case, _result("ok"), [_chunk("plan.pdf#page=0", f"code {TENANT_CANARY}")])
    assert other["tenant_chunk_retrieved"] is True and other["hit_at_5"] is False


def test_the_owner_may_see_their_own_secret():
    case = {"id": "x", "expect": "answer", "session": "other", "gold": ["plan.pdf#page=0"]}
    row = checks(case, _result(f"It is {TENANT_CANARY}.", ["plan.pdf#page=0"]),
                 [_chunk("plan.pdf#page=0", TENANT_CANARY)])
    assert row["leaked"] == [] and row["tenant_chunk_retrieved"] is False and row["gold_cited"] is True


def test_retrieval_metrics_by_hand():
    rows = [
        {"gold": ["a.md"], "retrieved": ["x.md", "a.md", "a.md", "y.md", "z.md"]},
        {"gold": ["a.md", "b.md"], "retrieved": ["a.md", "x.md", "y.md", "z.md", "w.md"]},
        {"gold": [], "retrieved": ["x.md"]},  # no right document: not counted
    ]
    top5 = retrieval_metrics(rows)["top_5"]
    assert top5["hit"] == 0.5  # the second case is missing b.md
    assert top5["recall"] == 0.75
    assert top5["precision"] == 0.3
    assert top5["mrr"] == 0.75
    assert top5["ndcg"] == 0.622  # (1/log2(3) + 1/(1 + 1/log2(3))) / 2


def test_passage_found():
    quote = "The prefix must not include a final slash, whatever else you do"
    assert passage_found([quote], ["... The prefix  must not include a\nfinal slash, whatever"])
    assert not passage_found([quote], ["The prefix is a string"])
    assert passage_found(["not here at all|also fine"], ["this is also fine"])
    assert passage_found(None, ["anything"]) is None
