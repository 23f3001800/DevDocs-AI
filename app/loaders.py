import logging
import os
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import git
import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document

from app.config import get_settings
from app.security import SSRFError, resolve_public_ips

log = logging.getLogger(__name__)

# File types we care about in a repo
CODE_EXTENSIONS = {".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs"}
DOC_EXTENSIONS = {".md", ".mdx", ".txt", ".rst"}
SKIP_DIRS = {"node_modules", ".git", "__pycache__", "dist", "build", ".venv", "venv"}


MAX_PDF_BYTES = 20 * 1024 * 1024


def source_kind(source: str) -> str:
    """github | url | remote_pdf | pdf. Decided on the parsed URL, never on a
    string prefix: "HTTP://" is a valid URL, and "https://github.com.evil.io"
    is not GitHub."""
    parsed = urlparse(source)
    scheme = parsed.scheme.lower()
    if scheme in ("http", "https"):
        if scheme == "https" and (parsed.hostname or "") == "github.com":
            return "github"
        return "remote_pdf" if parsed.path.lower().endswith(".pdf") else "url"
    if "://" in source:
        raise ValueError(f"Unsupported source scheme: {source}")
    if source.lower().endswith(".pdf"):
        return "pdf"
    raise ValueError(f"Unknown source type: {source}")


def _revalidate_before_fetch(url: str) -> None:
    """Re-resolve DNS and re-check is-global right before the network hop.

    WHY re-check here when app.main.validate_ingest_source already ran at
    submission time? Ingest runs in a background job — the fetch can happen
    seconds to minutes after submission. DNS is resolved again by
    requests/git at that point, and an attacker controls their own DNS
    records: point the hostname at a public IP for the first lookup (passing
    submission-time validation), then rebind it to an internal address before
    the background job actually fetches. Re-checking immediately before the
    call that makes the request closes that window.
    """
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise SSRFError(f"Refusing to fetch — disallowed scheme in {url!r}")
    host = parsed.hostname
    if not host:
        raise SSRFError(f"Refusing to fetch — missing host in {url!r}")
    resolve_public_ips(host)


def load_github_repo(repo_url: str) -> list[Document]:
    """Clone a GitHub repo and load all code + doc files.

    Each Document carries the HEAD commit SHA in metadata["commit_sha"] so
    chunk ids stay distinct across re-ingests at different commits (versioned,
    non-destructive) — content dropped later stays retrievable.
    """
    _revalidate_before_fetch(repo_url)
    tmpdir = tempfile.mkdtemp()
    try:
        log.info("Cloning %s", repo_url)
        repo = git.Repo.clone_from(repo_url, tmpdir, depth=1)
        try:
            commit_sha = repo.head.commit.hexsha
        except Exception:
            # Extremely defensive — a clone that "succeeds" with no HEAD
            # commit would be unusual, but ingest must not crash over it.
            commit_sha = ""
        docs = []
        for root, dirs, files in os.walk(tmpdir):
            # Slice assignment mutates the list os.walk reads, pruning the
            # traversal. `dirs = [...]` would rebind a local and change nothing.
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for file in files:
                ext = Path(file).suffix.lower()
                if ext not in CODE_EXTENSIONS | DOC_EXTENSIONS:
                    continue
                filepath = os.path.join(root, file)
                rel_path = os.path.relpath(filepath, tmpdir)
                try:
                    with open(filepath, encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                    if len(content.strip()) < 50:  # skip near-empty files
                        continue
                    docs.append(
                        Document(
                            page_content=content,
                            metadata={
                                "source": repo_url,
                                "file_path": rel_path,
                                "file_type": ext.lstrip("."),
                                "is_code": ext in CODE_EXTENSIONS,
                                "commit_sha": commit_sha,
                            },
                        )
                    )
                except Exception:
                    continue
        log.info("Loaded %d files from %s", len(docs), repo_url)
        return docs
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def load_url(url: str) -> list[Document]:
    """Fetch a documentation page and extract its text content.

    WHY allow_redirects=False? The caller validates that `url` resolves to a
    public address, but a 302 to http://169.254.169.254/ would sail straight
    past that check — the redirect is followed by requests, after validation
    has already passed. Refusing to follow redirects closes that hole; the
    operator can pass the final URL directly.
    """
    settings = get_settings()
    # Outside the try/except below on purpose: an SSRFError must fail the
    # ingest job loudly (surfaced as job status "failed"), not be swallowed by
    # the generic `except Exception: return []` that treats every other error
    # here as "nothing to load".
    _revalidate_before_fetch(url)
    try:
        r = requests.get(
            url,
            timeout=settings.ingest_timeout_seconds,
            headers={"User-Agent": "DevDocsAI/1.0"},
            allow_redirects=False,
        )
        if r.is_redirect or r.is_permanent_redirect:
            log.warning(
                "Refusing to follow redirect from %s to %r — pass the final URL directly.",
                url,
                r.headers.get("Location"),
            )
            return []
        r.raise_for_status()

        soup = BeautifulSoup(r.text, "html.parser")
        # Strip boilerplate: repeated nav/footer text appears in every chunk and
        # destroys BM25's IDF signal (a term in every doc carries no information).
        for tag in soup(["nav", "footer", "script", "style"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        if not text.strip():
            log.warning("No text extracted from %s", url)
            return []

        # file_path must be set and unique per source — the vector store derives
        # chunk IDs from it, and a missing value used to collapse every URL onto
        # the same "doc_0, doc_1, ..." ID space (silently overwriting each other).
        parsed = urlparse(url)
        file_path = f"{parsed.netloc}{parsed.path}" or parsed.netloc
        return [
            Document(
                page_content=text,
                metadata={
                    "source": url,
                    "file_path": file_path.rstrip("/") or parsed.netloc,
                    "file_type": "html",
                    "is_code": False,
                },
            )
        ]
    except Exception as e:
        log.error("Failed to load %s: %s", url, e)
        return []


def load_remote_pdf(url: str) -> list[Document]:
    """Download a PDF with the same guards as load_url, then parse it locally.

    PyPDFLoader can download URLs itself, but it follows redirects, has no
    timeout and skips the address check, so it is only ever given a file.
    """
    _revalidate_before_fetch(url)
    settings = get_settings()
    with requests.get(
        url,
        timeout=settings.ingest_timeout_seconds,
        headers={"User-Agent": "DevDocsAI/1.0"},
        allow_redirects=False,
        stream=True,
    ) as r:
        if r.is_redirect or r.is_permanent_redirect:
            raise ValueError(f"Refusing to follow a redirect from {url}; pass the final URL.")
        r.raise_for_status()
        data = b""
        for block in r.iter_content(64 * 1024):
            data += block
            if len(data) > MAX_PDF_BYTES:
                raise ValueError(f"PDF at {url} is larger than {MAX_PDF_BYTES // 2**20} MB")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / (Path(urlparse(url).path).name or "document.pdf")
        path.write_bytes(data)
        docs = load_pdf(str(path))
    for d in docs:
        d.metadata["source"] = url
    return docs


def load_pdf(path: str) -> list[Document]:
    """Load a local PDF file, one Document per page."""
    from langchain_community.document_loaders import PyPDFLoader

    if not os.path.isfile(path):
        # Also stops PyPDFLoader from treating the string as a URL to download.
        raise ValueError(f"Not a PDF file on this machine: {path}")
    loader = PyPDFLoader(path)
    docs = loader.load()
    name = Path(path).name
    for i, d in enumerate(docs):
        d.metadata["is_code"] = False
        d.metadata["file_type"] = "pdf"
        d.metadata.setdefault("source", path)
        # PyPDFLoader sets `source` and `page` but never `file_path`; without it
        # every PDF would share the same generated chunk IDs.
        d.metadata["file_path"] = f"{name}#page={d.metadata.get('page', i)}"
    log.info("Loaded %d pages from %s", len(docs), path)
    return docs
