"""BM25 scoring, chunk-to-file aggregation and rank fusion."""
import re
from collections import Counter

import numpy as np

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_SUBWORD = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_STOP = frozenset("a an and are as at be but by for from has have i if in into is it its my no not of on or "
                  "so such that the their then there these they this to was we were when which will with you".split())


def tokenize(text: str) -> list[str]:
    """Lowercased identifiers plus their snake_case / camelCase parts."""
    out = []
    for word in _WORD.findall(text):
        whole = word.lower().strip("_")
        parts = [p.lower() for p in _SUBWORD.findall(word)]
        out.extend(t for t in ([whole] if parts == [whole] else [whole, *parts]) if len(t) > 1 and t not in _STOP)
    return out


class BM25Query:
    """Term statistics for one query over one snapshot; any (k1, b) scores cheaply.

    Uses the Lucene BM25 formula. Repeated query terms count each time.
    """

    def __init__(self, query: str, docs: list[Counter], lengths: np.ndarray):
        terms = Counter(tokenize(query))
        rows = []
        self.weights = []
        n = len(docs)
        for term, count in terms.items():
            tf = np.fromiter((d.get(term, 0) for d in docs), dtype=np.float32, count=n)
            df = int(np.count_nonzero(tf))
            if df:
                rows.append(tf)
                self.weights.append(count * np.log(1 + (n - df + 0.5) / (df + 0.5)))
        self.tf = np.stack(rows) if rows else np.zeros((0, n), dtype=np.float32)
        self.weights = np.array(self.weights, dtype=np.float32)
        self.rel_len = lengths / lengths.mean()

    def scores(self, k1: float, b: float) -> np.ndarray:
        norm = k1 * (1 - b + b * self.rel_len)
        return self.weights @ (self.tf / (self.tf + norm))


def to_files(scores: np.ndarray, file_ids: np.ndarray, n_files: int, agg: str) -> np.ndarray:
    """Combine chunk scores per file: the best chunk, or the sum of the best three."""
    if agg == "max":
        out = np.full(n_files, -np.inf)
        np.maximum.at(out, file_ids, scores)
        return out
    order = np.lexsort((-scores, file_ids))
    ids = file_ids[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    position = np.arange(len(ids)) - np.repeat(starts, np.diff(np.r_[starts, len(ids)]))
    keep = position < 3
    return np.bincount(ids[keep], weights=scores[order][keep], minlength=n_files)


def ranks(scores: np.ndarray) -> np.ndarray:
    """1-based ranks, best first; tied files all take the worst rank of the tie."""
    ordered = np.sort(-scores)
    return np.searchsorted(ordered, -scores, side="right")


def rrf(bm25: np.ndarray, dense: np.ndarray, k: float, dense_weight: float) -> np.ndarray:
    """Weighted reciprocal rank fusion. Files BM25 never matched get no BM25 credit."""
    lexical = np.where(bm25 > 0, 1 / (k + ranks(bm25)), 0.0)
    return (1 - dense_weight) * lexical + dense_weight / (k + ranks(dense))
