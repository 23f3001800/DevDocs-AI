"""Chunk + embed a benchmark corpus once, cache it on disk, search it exactly.

WHY a cache: embedding ~35k chunks takes ~10 min on CPU per (corpus, model,
chunk size). Every other knob (BM25, fusion, reranking) can then be swept in
seconds against the cached vectors.

WHY exact search instead of Chroma: Chroma's HNSW is an approximation of exact
cosine search. Ranking by exact dot product on normalised vectors is the
quantity HNSW approximates, so the benchmark measures the model, not the ANN
index's recall.
"""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CACHE_DIR = Path(os.environ.get("DEVDOCS_EVAL_CACHE", Path.home() / ".cache" / "devdocs-ai-eval"))

# Same query instructions the app uses (one source of truth).
from app.vectorstore import QUERY_PREFIX  # noqa: E402


def split_text(text: str, chunk_size: int) -> list[str]:
    """The app's text splitter (app/chunker.py) with the same 10% overlap ratio."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_size // 10,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_text(text) or [text]


@dataclass
class ChunkIndex:
    texts: list[str]
    doc_ids: list[str]
    vectors: np.ndarray  # (n_chunks, dim), L2-normalised, float32
    model: str

    def search(self, query_vectors: np.ndarray, k: int) -> np.ndarray:
        """Top-k chunk indices per query by exact cosine similarity."""
        scores = query_vectors @ self.vectors.T
        top = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
        order = np.take_along_axis(scores, top, axis=1).argsort(axis=1)[:, ::-1]
        return np.take_along_axis(top, order, axis=1)


def _load_model(model: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model)


def encode(model_name: str, texts: list[str], is_query: bool, model=None) -> np.ndarray:
    model = model or _load_model(model_name)
    prefix = QUERY_PREFIX.get(model_name, "") if is_query else ""
    return model.encode(
        [prefix + t for t in texts],
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)


def build(corpus_key: str, corpus: list[dict], model_name: str, chunk_size: int) -> ChunkIndex:
    """Load from cache or build (chunk → embed → save)."""
    tag = hashlib.sha1(f"{corpus_key}|{model_name}|{chunk_size}".encode()).hexdigest()[:10]
    path = CACHE_DIR / f"{corpus_key}-{model_name.replace('/', '_')}-{chunk_size}-{tag}.npz"
    if path.exists():
        data = np.load(path, allow_pickle=False)
        return ChunkIndex(list(data["texts"]), list(data["doc_ids"]), data["vectors"], model_name)

    texts, doc_ids = [], []
    for doc in corpus:
        for piece in split_text(doc["text"], chunk_size):
            texts.append(piece)
            doc_ids.append(doc["doc_id"])
    vectors = encode(model_name, texts, is_query=False)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, texts=np.array(texts), doc_ids=np.array(doc_ids), vectors=vectors)
    return ChunkIndex(texts, doc_ids, vectors, model_name)
