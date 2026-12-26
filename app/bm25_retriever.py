"""BM25 sparse retrieval, tuned for developer documentation.

BM25 matches literal tokens (identifiers, error codes, version strings) that
dense embeddings blur. It is off by default (RETRIEVAL_SPARSE=false): on the
DEV benchmarks the tuned hybrid tied dense-only, and on TEST it was ~1 nDCG
point ahead (the earlier benchmark (git history, commit 840571d)). It stays
available, tuned, for corpora where exact tokens matter more.

What was tuned on the DEV benchmarks (the earlier benchmark (git history, commit 840571d)):

1. **Tokenizer**: Lucene's 33-word English stop list + Snowball stemming
   (+0.016 nDCG@10, CI above 0). Identifier splitting (`getElementById` →
   get / element / id, keeping the whole token too) is implemented but off:
   +0.002, within noise. k1=1.5, b=0.75 beat the five other grid points.
2. **Scoring as one sparse matrix**: BM25 term weights are precomputed into a
   CSC matrix at index time, so a query is a column slice and a mat-vec product
   instead of a Python loop over every document (~1.4 ms p50 on a 40k-chunk corpus).
   Scores are identical to `rank_bm25.BM25Okapi` (tests/test_units.py checks).
"""

import re
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy import sparse

# Lucene's EnglishAnalyzer default stop set: small and conservative, so words
# that carry meaning in docs ("get", "call", "return") survive.
LUCENE_STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with".split()
)
_WORD = re.compile(r"\w+")
# camelCase / PascalCase / ACRONYMWord pieces; digits stay attached (base64, v2).
_PIECE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+\d*|[A-Z]+\d*|\d+")


@lru_cache(maxsize=1)
def _stemmer():
    import snowballstemmer

    return snowballstemmer.stemmer("english")


@lru_cache(maxsize=200_000)
def _stem(token: str) -> str:
    return _stemmer().stemWord(token)


def tokenize(
    text: str, stopwords: bool = True, stem: bool = True, split_identifiers: bool = True
) -> list[str]:
    """Tokenisation MUST be identical for corpus and query, or recall silently drops."""
    out: list[str] = []
    for raw in _WORD.findall(text):
        tokens = [raw.lower()]
        if split_identifiers:
            pieces = [p for seg in raw.split("_") if seg for p in _PIECE.findall(seg)]
            if len(pieces) > 1:
                tokens += [p.lower() for p in pieces]
        for token in tokens:
            if stopwords and token in LUCENE_STOPWORDS:
                continue
            out.append(_stem(token) if stem else token)
    return out


class BM25Retriever:
    def __init__(
        self,
        k1: float | None = None,
        b: float | None = None,
        stopwords: bool | None = None,
        stem: bool | None = None,
        split_identifiers: bool | None = None,
        epsilon: float = 0.25,
    ):
        from app.config import get_settings

        s = get_settings()
        self.k1 = s.bm25_k1 if k1 is None else k1
        self.b = s.bm25_b if b is None else b
        self.tokenizer_options = {
            "stopwords": s.bm25_stopwords if stopwords is None else stopwords,
            "stem": s.bm25_stem if stem is None else stem,
            "split_identifiers": (
                s.bm25_split_identifiers if split_identifiers is None else split_identifiers
            ),
        }
        self.epsilon = epsilon  # rank_bm25's floor for negative IDF
        self.corpus: list[str] = []
        self.metadatas: list[dict] = []
        self.ids: list[str] = []
        self.bm25 = None  # the (docs x vocab) weight matrix; None when empty
        self._vocab: dict[str, int] = {}

    def tokenize(self, text: str) -> list[str]:
        return tokenize(text, **self.tokenizer_options)

    def build_index(
        self,
        documents: list[str],
        metadatas: list[dict],
        ids: list[str] | None = None,
    ):
        """Tokenise the corpus and precompute every BM25 term weight."""
        self.corpus = documents
        self.metadatas = metadatas
        # IDs let the fusion step key on a stable identifier instead of the
        # document text (which is huge, and collides for duplicate content).
        self.ids = list(ids) if ids is not None else [str(i) for i in range(len(documents))]
        self._owner_index: dict[str, np.ndarray] = {}
        if not documents:
            self.bm25, self._vocab = None, {}
            return

        vocab: dict[str, int] = {}
        rows, cols, tfs, lengths = [], [], [], []
        for row, doc in enumerate(documents):
            tokens = self.tokenize(doc)
            lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                rows.append(row)
                cols.append(vocab.setdefault(term, len(vocab)))
                tfs.append(tf)
        n_docs = len(documents)
        rows, cols, tfs = np.array(rows), np.array(cols), np.array(tfs, dtype=np.float64)
        lengths = np.array(lengths, dtype=np.float64)
        avgdl = lengths.sum() / n_docs

        # IDF exactly as rank_bm25.BM25Okapi: negative values floored at
        # epsilon x mean IDF, so very common terms still contribute a little.
        df = np.bincount(cols, minlength=len(vocab)).astype(np.float64)
        idf = np.log(n_docs - df + 0.5) - np.log(df + 0.5)
        floor = self.epsilon * (idf.sum() / len(idf))
        idf = np.where(idf < 0, floor, idf)

        norm = self.k1 * (1 - self.b + self.b * lengths[rows] / avgdl) if avgdl else self.k1
        weights = idf[cols] * tfs * (self.k1 + 1) / (tfs + norm)
        self.bm25 = sparse.csc_matrix((weights, (rows, cols)), shape=(n_docs, len(vocab)))
        self._vocab = vocab

    def get_scores(self, query: str) -> np.ndarray:
        if self.bm25 is None:
            return np.zeros(0)
        counts = Counter(t for t in self.tokenize(query) if t in self._vocab)
        if not counts:
            return np.zeros(self.bm25.shape[0])
        cols = [self._vocab[t] for t in counts]
        return self.bm25[:, cols] @ np.array(list(counts.values()), dtype=np.float64)

    def _candidates(self, owner: str) -> np.ndarray:
        if owner not in self._owner_index:
            self._owner_index[owner] = np.array(
                [i for i, m in enumerate(self.metadatas) if m.get("owner") == owner], dtype=int
            )
        return self._owner_index[owner]

    def search(self, query: str, k: int = 10, owner: str | None = None) -> list[dict]:
        """Return up to k hits as {id, content, metadata, score}, best first.

        No `score > 0` filter: IDF is floored, not zeroed, so a legitimate
        match can score low. Relevance is the reranker's job, not a sign check.

        `owner` isolation is applied BEFORE the top-k cut (sparse search has no
        native metadata filter), so filtering never starves the result set.
        Chunks with no `owner` key never match, so legacy chunks stay private.
        """
        if self.bm25 is None:
            return []
        scores = self.get_scores(query)
        candidate_idx = self._candidates(owner) if owner is not None else np.arange(len(scores))
        if not len(candidate_idx):
            return []
        # Stable sort keeps index order on ties, matching the previous behaviour.
        order = candidate_idx[np.argsort(-scores[candidate_idx], kind="stable")[:k]]
        return [
            {
                "id": self.ids[i],
                "content": self.corpus[i],
                "metadata": self.metadatas[i],
                "score": float(scores[i]),
            }
            for i in order
        ]
