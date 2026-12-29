"""Run retrieval configurations over issues and collect gold-file ranks."""
import json
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .data import Issue
from .metrics import gold_rank
from .retrieve import BM25Query, rrf, to_files, tokenize
from .snapshots import RepoIndex

WORKERS = 4


def key(config: dict) -> str:
    return json.dumps(config, sort_keys=True)


class _Scorer:
    """File scores for one issue; shared work is computed once across configs."""

    def __init__(self, issue, entries, index, counters, vectors, query_vector):
        self.paths = [p for p, _ in entries]
        chunks = [index.files[e] for e in entries]
        self.file_ids = np.repeat(np.arange(len(entries)), [len(c) for c in chunks])
        self.issue, self.entries, self.counters = issue, entries, counters
        self.chunks, self.vectors, self.query_vector = chunks, vectors, query_vector
        self._bm25: dict[str, BM25Query] = {}
        self._similarity = None

    def bm25(self, c: dict) -> np.ndarray:
        unit = c["unit"]
        if unit not in self._bm25:
            docs = [d for e in self.entries for d in self.counters(e)[unit]]
            lengths = np.array([d.total() for d in docs], dtype=np.float32)
            self._bm25[unit] = BM25Query(self.issue.text, docs, lengths)
        scores = self._bm25[unit].scores(c["k1"], c["b"])
        return scores if unit == "file" else to_files(scores, self.file_ids, len(self.paths), c["agg"])

    def dense(self, c: dict) -> np.ndarray:
        if self._similarity is None:
            self._similarity = self.vectors.rows([k.content_hash for f in self.chunks for k in f]) @ self.query_vector
        return to_files(self._similarity, self.file_ids, len(self.paths), c["agg"])

    def files(self, config: dict) -> dict[str, float]:
        """Retrieved files and their scores."""
        if config["system"] == "bm25":
            scores = self.bm25(config)
            return {p: float(s) for p, s in zip(self.paths, scores) if s > 0}
        if config["system"] == "dense":
            scores = self.dense(config)
        else:
            scores = rrf(self.bm25(config["bm25"]), self.dense(config["dense"]), config["rrf_k"], config["dense_weight"])
        return dict(zip(self.paths, map(float, scores)))


def _run_repo(repo: str, issues: list[Issue], configs: list[dict], top: int) -> list[dict]:
    index = RepoIndex(repo)
    cache: dict = {}

    def counters(entry):
        if entry not in cache:
            chunks = index.files[entry]
            whole = Counter(tokenize(entry[0]))
            for c in chunks:
                whole.update(tokenize(c.code))
            cache[entry] = {"chunk": [Counter(tokenize(c.embed_text)) for c in chunks], "file": [whole]}
        return cache[entry]

    vectors = queries = None
    if any(c["system"] != "bm25" for c in configs):
        from .embed import VectorStore
        store = VectorStore()
        vectors = store.repo_matrix(index, [i.commit for i in issues])
        queries = store.queries([i.text for i in issues])

    records = []
    for n, issue in enumerate(issues):
        try:
            entries = index.snapshot(issue.commit)
            scorer = _Scorer(issue, entries, index, counters, vectors, queries[n] if queries is not None else None)
            for config in configs:
                scores = scorer.files(config)
                record = {"instance_id": issue.instance_id, "config": key(config), "rank": gold_rank(scores, issue.gold)}
                if top:
                    record["gold"] = sorted(issue.gold)
                    record["top"] = sorted(scores, key=lambda p: (-scores[p], p))[:top]
                records.append(record)
        except Exception:  # a failed issue is a miss, never dropped from the denominator
            error = traceback.format_exc()
            records.extend({"instance_id": issue.instance_id, "config": key(c), "rank": None, "error": error}
                           for c in configs)
    index.save()
    return records


def run(issues: list[Issue], configs: list[dict], top: int = 0) -> dict[str, dict[str, dict]]:
    """config key -> instance_id -> record."""
    by_repo = defaultdict(list)
    for issue in issues:
        by_repo[issue.repo].append(issue)
    out: dict[str, dict[str, dict]] = {key(c): {} for c in configs}
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(_run_repo, r, i, configs, top)
                for r, i in sorted(by_repo.items(), key=lambda x: -len(x[1]))]
        for job in jobs:
            for record in job.result():
                out[record["config"]][record["instance_id"]] = record
    return out
