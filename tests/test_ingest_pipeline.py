"""Fixes from the pipeline review: page encoding, repo limits, failed loads
reported as failed, translations, outdated chunks, chunk context, symlinks."""

import subprocess
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from app import loaders
from app.chunker import chunk_documents
from app.config import get_settings
from app.vectorstore import VectorStore, embedding_text
from scripts import ingest as ingest_module


class _Response:
    is_redirect = is_permanent_redirect = False
    headers: dict = {}

    def __init__(self, body=b"", redirect=False):
        self.body, self.is_redirect = body, redirect

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, size):
        yield self.body


@pytest.fixture
def page(monkeypatch):
    monkeypatch.setattr(loaders, "_revalidate_before_fetch", lambda url: None)

    def serve(response):
        monkeypatch.setattr(loaders.requests, "get", lambda *a, **k: response)

    return serve


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A local git repository; returns (folder, commit function)."""
    monkeypatch.setattr(loaders, "_revalidate_before_fetch", lambda url: None)
    folder = tmp_path / "repo"
    folder.mkdir()

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=folder, check=True, capture_output=True,
        )

    def commit(files):
        for name, text in files.items():
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        git("add", "-A")
        git("commit", "-qm", "x")

    git("init", "-q")
    return folder, commit


TEXT = "Some documentation that is long enough to be loaded by the loader. "


def test_web_page_keeps_its_own_encoding(page):
    page(_Response('<meta charset="utf-8"><p>it’s a pilcrow ¶ café</p>'.encode()))
    assert loaders.load_url("https://example.com/a")[0].page_content == "it’s a pilcrow ¶ café"


@pytest.mark.parametrize(
    "response",
    [_Response(redirect=True), _Response(b"<nav>menu</nav>"), _Response(b"x" * (6 * 2**20))],
    ids=["redirect", "no text", "too big"],
)
def test_a_page_that_cannot_be_read_is_an_error(page, response):
    page(response)
    with pytest.raises(ValueError):
        loaders.load_url("https://example.com/a")


def test_repo_symlinks_are_never_followed(repo, tmp_path):
    folder, commit = repo
    secret = tmp_path / "server-secret.txt"
    secret.write_text("TOP-SECRET " * 20)
    (folder / "notes.md").symlink_to(secret)
    commit({"README.md": TEXT})
    docs = loaders.load_github_repo(folder.as_uri())
    assert [d.metadata["file_path"] for d in docs] == ["README.md"]
    assert "TOP-SECRET" not in docs[0].page_content


def test_translations_are_skipped_only_next_to_english(repo):
    folder, commit = repo
    commit({"docs/en/a.md": TEXT, "docs/de/a.md": TEXT, "docs/zh-hant/a.md": TEXT,
            "docs/api/a.md": TEXT, "manual/fr/a.md": TEXT})
    paths = {d.metadata["file_path"] for d in loaders.load_github_repo(folder.as_uri())}
    assert paths == {"docs/en/a.md", "docs/api/a.md", "manual/fr/a.md"}


def test_clone_limits(repo, monkeypatch, tmp_path):
    folder, commit = repo
    commit({"big.txt": "x" * 3 * 2**20})
    monkeypatch.setattr(loaders, "get_settings", lambda: SimpleNamespace(
        ingest_max_repo_mb=1, ingest_clone_timeout_seconds=60))
    with pytest.raises(ValueError, match="larger than 1 MB"):
        loaders._clone(folder.as_uri(), str(tmp_path / "copy"))
    with pytest.raises(ValueError, match="Could not clone"):
        loaders._clone((tmp_path / "missing").as_uri(), str(tmp_path / "copy2"))


def test_too_many_chunks_fails_before_embedding(monkeypatch):
    monkeypatch.setattr(ingest_module, "load_url", lambda s: [
        Document(page_content=TEXT * 100, metadata={"source": s, "file_path": "a"})])
    monkeypatch.setattr(ingest_module, "VectorStore", lambda: pytest.fail("embedded"))
    monkeypatch.setattr(ingest_module, "get_settings", lambda: SimpleNamespace(ingest_max_chunks=2))
    with pytest.raises(ValueError, match="too large"):
        ingest_module.ingest("https://example.com/big", owner="o")


def test_reingest_replaces_only_this_owners_old_version(repo, monkeypatch):
    folder, commit = repo
    url = folder.as_uri()
    monkeypatch.setattr(ingest_module, "source_kind", lambda s: "github")
    commit({"old.md": TEXT + "old", "keep.md": TEXT + "v1"})
    for owner in ("pipe-a", "pipe-b"):
        ingest_module.ingest(url, owner=owner)
    (folder / "old.md").unlink()
    commit({"keep.md": TEXT + "v2"})
    ingest_module.ingest(url, owner="pipe-a")

    def stored(owner):
        return sorted(VectorStore().collection.get(where={"owner": owner})["documents"])

    assert stored("pipe-a") == [TEXT + "v2"]
    assert stored("pipe-b") == [TEXT + "old", TEXT + "v1"]


def test_large_writes_are_split_into_batches(monkeypatch):
    monkeypatch.setattr("app.vectorstore.UPSERT_BATCH", 2)
    vs = VectorStore()
    sizes, upsert = [], vs.collection.upsert
    monkeypatch.setattr(vs, "collection", SimpleNamespace(
        upsert=lambda **k: (sizes.append(len(k["ids"])), upsert(**k))))
    docs = [Document(page_content=f"text {i}", metadata={"source": "batch", "chunk_index": i})
            for i in range(5)]
    assert vs.upsert(docs) == 5 and sizes == [2, 2, 1]


def test_chunks_know_their_file_and_heading():
    text = "# Guide { #guide }\n\n" + "intro " * 200 + "\n\n## Limits\n\n```\n# not a heading\n```\n" + "word " * 400
    chunks = chunk_documents([Document(page_content=text, metadata={
        "file_path": "0123456789ab_guide.md", "file_type": "md"})])
    assert chunks[0].metadata["heading"] == "Guide"
    assert chunks[-1].metadata["heading"] == "Limits"
    # Only the vector sees the label, and the random upload prefix is dropped.
    assert embedding_text(chunks[-1]).startswith("guide.md > Limits\n")
    assert not chunks[-1].page_content.startswith("guide.md")


def test_defaults_are_bounded():
    s = get_settings()
    assert s.ingest_max_chunks <= 41_666 and s.ingest_skip_translations
