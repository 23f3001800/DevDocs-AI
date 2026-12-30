"""Regression tests for the issues found in the December 2026 code review."""

import asyncio
import pathlib
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import get_settings
from tests.conftest import fresh_ip_headers, session_headers

client = TestClient(main.app)


async def _fake_answer(*args, **kwargs):
    yield "token", "An answer."
    yield "sources", []


# ── 1. The free limit cannot be reset by dropping the cookie ──
def test_new_cookies_from_one_ip_share_the_ip_limit(monkeypatch):
    monkeypatch.setattr(main, "ask_stream", _fake_answer)
    monkeypatch.setattr(main.settings, "free_daily_limit_per_ip", 3)
    ip = fresh_ip_headers()
    blocked = []
    for _ in range(5):
        fresh = TestClient(main.app)  # no cookie: a new session every time
        r = fresh.post("/ask", json={"question": "How?"}, headers=ip)
        blocked.append("limit_reached" in r.text)
    assert blocked == [False, False, False, True, True]


def test_the_server_wide_cap_applies_to_everyone(monkeypatch):
    monkeypatch.setattr(main, "ask_stream", _fake_answer)
    monkeypatch.setattr(main.settings, "free_daily_limit_total", 0)
    r = client.post("/ask", json={"question": "How?"}, headers=session_headers())
    assert "Today's free questions are used up" in r.text


def test_a_full_bucket_takes_nothing_from_the_others():
    from app.database import get_usage_count, reserve_usage_all

    day = "2026-02-02"
    assert reserve_usage_all([("s-a", 5), ("ip:x", 1)], day) is None
    assert reserve_usage_all([("s-b", 5), ("ip:x", 1)], day) == "ip:x"
    assert get_usage_count("s-b", day) == 0  # rolled back


# ── 2. URLs are routed on the parsed, lower-cased scheme ──────
@pytest.mark.parametrize(
    "source, kind",
    [
        ("HTTP://example.com/report.pdf", "remote_pdf"),
        ("https://example.com/guide", "url"),
        ("https://github.com/encode/httpx", "github"),
        ("https://github.com.evil.io/x", "url"),
        ("/srv/manual.pdf", "pdf"),
    ],
)
def test_source_kind(source, kind):
    from app.loaders import source_kind

    assert source_kind(source) == kind


def test_unsupported_schemes_are_refused():
    from app.loaders import source_kind

    with pytest.raises(ValueError):
        source_kind("file:///etc/passwd.pdf")


def test_the_pdf_loader_never_downloads(monkeypatch):
    import langchain_community.document_loaders.pdf as pdf

    from app.loaders import load_pdf

    monkeypatch.setattr(pdf.requests, "get", lambda *a, **k: pytest.fail("downloaded"))
    with pytest.raises(ValueError, match="Not a PDF file"):
        load_pdf("HTTP://example.com/report.pdf")


def test_remote_pdfs_are_checked_and_not_redirected(monkeypatch):
    from app import loaders

    checked, calls = [], []
    monkeypatch.setattr(loaders, "resolve_public_ips", lambda host: checked.append(host))

    class Redirect:
        is_redirect = True
        is_permanent_redirect = False
        headers = {"Location": "http://10.0.0.1/"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_get(url, **kwargs):
        calls.append(kwargs)
        return Redirect()

    monkeypatch.setattr(loaders.requests, "get", fake_get)
    with pytest.raises(ValueError, match="redirect"):
        loaders.load_remote_pdf("HTTP://example.com/report.pdf")
    assert checked == ["example.com"]
    assert calls[0]["allow_redirects"] is False and calls[0]["timeout"]


# ── 3. /ingest cannot read files on the server ────────────────
def test_ingest_refuses_server_paths():
    r = client.post("/ingest", json={"source": "/opt/data/secret.pdf"}, headers=session_headers())
    assert r.status_code == 400


# ── 4. LLM calls have a time limit ────────────────────────────
def test_llm_clients_have_timeouts():
    from app.llm_providers import GeminiProvider, OpenRouterProvider

    seconds = get_settings().llm_timeout_seconds
    assert GeminiProvider(api_key="k").client._api_client._http_options.timeout == seconds * 1000
    assert OpenRouterProvider(api_key="k").async_client.timeout == seconds


# ── 5. Deleted data is really gone ────────────────────────────
def test_an_uploaded_file_is_removed_after_ingest(monkeypatch):
    upload_dir = pathlib.Path(get_settings().upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    path = upload_dir / "abc_manual.pdf"
    path.write_bytes(b"%PDF-1.4")
    main._jobs["j1"] = {"status": "queued"}
    monkeypatch.setattr(main, "run_ingest", lambda *a, **k: (_ for _ in ()).throw(ValueError()))
    main._run_ingest_job("j1", str(path), "owner")
    assert not path.exists()


def test_idle_sessions_are_erased():
    from app.database import add_message, create_conversation, list_conversations

    owner = "11111111-1111-4111-8111-111111111111"
    conv = create_conversation(owner, "old chat")
    add_message(conv["id"], "user", "hello")
    later = datetime.now(UTC) + timedelta(seconds=get_settings().session_max_age_seconds + 60)
    assert main.expire_stale_sessions(now=later) >= 1
    assert list_conversations(owner) == []


# ── 7. Only the sources the model used are shown ──────────────
def _stream_with(monkeypatch, *tokens):
    from app import chain

    chunks = [
        {"id": str(i), "content": f"text {i}", "metadata": {"file_path": f"f{i}.md"},
         "rerank_score": 1.0, "relevance": 0.9}
        for i in (1, 2, 3)
    ]

    class _Retriever:
        def retrieve(self, *args, **kwargs):
            return chunks

    async def fake_stream(*args, **kwargs):
        for t in tokens:
            yield t

    monkeypatch.setattr(chain, "get_retriever", lambda: _Retriever())
    monkeypatch.setattr(chain.llm_manager, "stream", fake_stream)

    async def run():
        return [e async for e in chain.ask_stream("How does it work?", owner="o")]

    events = asyncio.run(run())
    text = "".join(p for k, p in events if k == "token")
    sources = next(p for k, p in events if k == "sources")
    mode = next(p for k, p in events if k == "metrics")["answer_mode"]
    return text, sources, mode


def test_only_cited_chunks_become_sources(monkeypatch):
    text, sources, mode = _stream_with(monkeypatch, "Use X.", "\n[[SOUR", "CES: 3, 1, 3]]")
    assert (text, sources, mode) == ("Use X.", ["f3.md", "f1.md"], "grounded")


def test_a_refusal_shows_no_sources(monkeypatch):
    text, sources, mode = _stream_with(monkeypatch, "Not in the docs.\n[[SOURCES: none]]")
    assert (text, sources, mode) == ("Not in the docs.", [], "not_found")


def test_brackets_in_code_are_not_lost(monkeypatch):
    text, sources, _ = _stream_with(monkeypatch, "Use `a[[0]]` here.")
    assert text == "Use `a[[0]]` here." and sources == ["f1.md", "f2.md", "f3.md"]


@pytest.mark.parametrize("ending", [".", "**", "`\n", " ).\n"])
def test_source_line_is_hidden_even_with_punctuation_after_it(ending):
    from app.chain import _TrailerFilter

    trailer = _TrailerFilter()
    shown = trailer.feed("Every two weeks ") + trailer.feed("[[SOURCES: 1, 2]]" + ending)
    rest, numbers = trailer.finish()
    assert shown + rest == "Every two weeks" and numbers == [1, 2]


@pytest.mark.parametrize(
    "answer, shown, numbers",
    [
        ("In env vars [[SOURCES: 1, 2]].\n\n[[SOURCES: 1, 2]]", "In env vars.", [1, 2]),
        ("First [[SOURCES: 2]]. Second.\n[[SOURCES: 1]].", "First. Second.", [2, 1]),
        ("Use a [[SOURCES: 3]] and more text.", "Use a and more text.", [3]),
        ("Index a[[0]] here.\n[[SOURCES: 1]]", "Index a[[0]] here.", [1]),
    ],
)
def test_source_tags_inside_the_answer_are_hidden(answer, shown, numbers):
    from app.chain import _TrailerFilter

    trailer = _TrailerFilter()
    streamed = "".join(trailer.feed(answer[i:i + 5]) for i in range(0, len(answer), 5))
    rest, found = trailer.finish()
    assert streamed + rest == shown
    assert found == numbers
