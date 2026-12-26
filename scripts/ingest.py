import argparse
import logging
import time

from app.chunker import chunk_documents
from app.config import configure_logging, get_settings
from app.loaders import load_github_repo, load_pdf, load_remote_pdf, load_url, source_kind
from app.vectorstore import VectorStore

log = logging.getLogger(__name__)


def ingest(source: str, owner: str | None = None) -> dict:
    """Load → chunk → embed → store.

    Returns {"chunks_added": int, "kind": str, "commit_sha": str} — the caller
    (app.main's ingest job) uses this to record a `sources` row.

    WHY `owner`? Retrieval is per-user private. Every chunk from this ingest
    is tagged metadata["owner"] = owner so it is only ever retrievable by
    that user (or an admin, who searches across every owner). `owner=None`
    (the CLI's default) leaves chunks untagged — untagged chunks are visible
    to nobody under the per-user filter, so CLI ingests without an explicit
    owner are effectively admin-only debugging aids, not user-facing content.
    """
    start = time.time()
    log.info("Ingesting: %s (owner=%s)", source, owner or "-")

    kind = source_kind(source)
    is_repo = kind == "github"
    loader = {
        "github": load_github_repo,
        "url": load_url,
        "remote_pdf": load_remote_pdf,
        "pdf": load_pdf,
    }[kind]
    docs = loader(source)
    kind = "pdf" if kind == "remote_pdf" else kind

    if not docs:
        raise ValueError(f"No readable documents found in {source}")

    # Repo docs already carry commit_sha from load_github_repo; URL/PDF docs
    # don't have one, so their chunk ids stay the same between ingests (see
    # vectorstore.make_chunk_id).
    commit_sha = docs[0].metadata.get("commit_sha", "") if is_repo else ""

    if owner:
        for d in docs:
            d.metadata["owner"] = owner

    chunks = chunk_documents(docs)
    if not chunks:
        raise ValueError(f"No readable text found in {source}. A scanned PDF has no text to read.")
    max_chunks = get_settings().ingest_max_chunks
    if len(chunks) > max_chunks:  # before embedding, which is the slow part
        raise ValueError(
            f"{source} is too large: {len(chunks):,} chunks, and the limit is {max_chunks:,}."
        )
    vs = VectorStore()

    # New chunks first, then this owner's outdated ones, so a failed re-ingest
    # never loses the copy that already works. Another user's copy of the same
    # source is never touched.
    added = vs.upsert(chunks)
    removed = vs.delete_stale(source, owner, keep=chunks)
    if removed:
        log.info("Removed %d outdated chunks of %s", removed, source)
    log.info("Ingested %d chunks in %.1fs — %d total in DB", added, time.time() - start, vs.count())
    return {"chunks_added": added, "kind": kind, "commit_sha": commit_sha}


if __name__ == "__main__":
    configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="GitHub URL, web URL, or PDF path")
    parser.add_argument("--owner", default=None, help="Tag ingested chunks as owned by this username")
    args = parser.parse_args()
    ingest(args.source, owner=args.owner)
