"""Small per-repo index for the demo, pinned to one commit and reusing stored embeddings."""
import json
from dataclasses import astuple, dataclass

import numpy as np
import yaml

from ..chunking import Chunk
from ..data import DATA, ROOT
from ..embed import Matrix, VectorStore
from ..evaluate import Scorer, term_counters
from ..snapshots import RepoIndex

INDEX_DIR = DATA / "demo"
# Each commit predates the fixes of every recent issue from that repo, so no example's answer is in the code.
REPOS = {
    "django/django": "8abacfc36",
    "scikit-learn/scikit-learn": "ae50210b6",
    "pytest-dev/pytest": "ae37a0137",
}
MAX_FILES, MAX_MATCHES = 10, 3


def _stem(repo: str):
    return INDEX_DIR / repo.replace("/", "__")


def build():
    from ..snapshots import _git
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    store = VectorStore()
    for repo, short in REPOS.items():
        source = RepoIndex(repo)
        commit, date = _git(source.git_dir, "log", "-1", "--format=%H %cs", short).decode().split()
        chunks = [c for entry in source.snapshot(commit) for c in source.files[entry]]
        vectors = store.get("document", [c.content_hash for c in chunks]).astype(np.float16)
        np.save(_stem(repo).with_suffix(".npy"), vectors)
        _stem(repo).with_suffix(".json").write_text(
            json.dumps({"repo": repo, "commit": commit, "date": date, "chunks": [astuple(c) for c in chunks]}))
        print(f"{repo:<28}{commit[:9]} {date}{len(chunks):>8,} chunks")


@dataclass
class DemoIndex:
    repo: str
    commit: str
    date: str
    files: dict[tuple[str, str], list[Chunk]]
    vectors: Matrix

    def __post_init__(self):
        self.entries = list(self.files)
        self.chunks = [c for e in self.entries for c in self.files[e]]
        self.counters = term_counters(self.files)
        for entry in self.entries:  # tokenize now, so the first search isn't slow
            self.counters(entry)
        self.configs = yaml.safe_load((ROOT / "configs" / "frozen.yaml").read_text())

    @classmethod
    def load(cls, repo: str) -> "DemoIndex":
        meta = json.loads(_stem(repo).with_suffix(".json").read_text())
        files: dict[tuple[str, str], list[Chunk]] = {}
        for row in meta["chunks"]:
            files.setdefault((row[0], ""), []).append(Chunk(*row))
        values = np.load(_stem(repo).with_suffix(".npy")).astype(np.float32)
        values /= np.linalg.norm(values, axis=1, keepdims=True)
        position = {Chunk(*row).content_hash: i for i, row in enumerate(meta["chunks"])}
        return cls(repo, meta["commit"], meta["date"], files, Matrix(position, values))

    def search(self, text: str, query_vector: np.ndarray | None) -> dict:
        """Top files per system, each with its best-matching chunks. Dense is None without a query vector."""
        scorer = Scorer(text, self.entries, self.files, self.counters, self.vectors, query_vector)
        systems = {"bm25": (scorer.files(self.configs["bm25"]), scorer.bm25_units(self.configs["bm25"]))}
        if query_vector is not None:
            systems["dense"] = (scorer.files(self.configs["dense"]), scorer.dense_chunks())
        order = {s: sorted(f, key=lambda p: (-f[p], p)) for s, (f, _) in systems.items()}
        rank = {s: {p: i + 1 for i, p in enumerate(o)} for s, o in order.items()}
        out = {"bm25": None, "dense": None}
        for system, (_, chunk_scores) in systems.items():
            out[system] = [{"path": path, "ranks": {s: rank[s].get(path) for s in rank},
                            "matches": self._matches(path, chunk_scores)} for path in order[system][:MAX_FILES]]
        return out

    def _matches(self, path: str, scores: np.ndarray) -> list[dict]:
        found = sorted((-scores[i], i) for i, c in enumerate(self.chunks) if c.path == path)
        matches, seen = [], set()
        for _, i in found:
            c = self.chunks[i]
            if c.qualified_name not in seen and len(matches) < MAX_MATCHES:
                seen.add(c.qualified_name)
                matches.append({"kind": c.kind, "name": c.qualified_name, "start": c.start_line, "end": c.end_line,
                                "code": c.code})
        return matches
