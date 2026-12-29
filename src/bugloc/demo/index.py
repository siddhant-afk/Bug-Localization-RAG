"""Small per-repo index for the demo, pinned to one commit and reusing stored embeddings."""
import json
from collections.abc import Callable, Iterator
from dataclasses import astuple, dataclass

import numpy as np
import yaml

from ..chunking import FUNCTION_KINDS, Chunk
from ..data import DATA, ROOT
from ..embed import Matrix, VectorStore
from ..evaluate import Scorer, term_counters
from ..functions import MAX_FILES, best_matches
from ..graph import build as build_workflow
from ..investigate import function_candidates, quote_lines, recent_function_gold
from ..llm import LLM
from ..snapshots import RepoIndex

INDEX_DIR = DATA / "demo"
# Each commit predates the fixes of every recent issue from that repo, so no example's answer is in the code.
REPOS = {
    "django/django": "8abacfc36",
    "scikit-learn/scikit-learn": "ae50210b6",
    "pytest-dev/pytest": "ae37a0137",
}
# Picked to show a range: clear wins, ties, one where BM25 does better (34883) and one miss (15483).
EXAMPLES = [
    "django__django-37438", "django__django-37531", "django__django-37377",
    "scikit-learn__scikit-learn-34816", "scikit-learn__scikit-learn-34883", "scikit-learn__scikit-learn-35440",
    "pytest-dev__pytest-15704", "pytest-dev__pytest-15483", "pytest-dev__pytest-15410",
]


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
    changed = {i["instance_id"]: sorted(map(list, i["functions"])) for i in recent_function_gold()}
    _examples_path().write_text(json.dumps({i: changed[i] for i in EXAMPLES}))


def _examples_path():
    return INDEX_DIR / "examples.json"


def example_functions() -> dict[str, list[list[str]]]:
    """[path, qualified name] of the existing functions each example's fix changed."""
    return json.loads(_examples_path().read_text())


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
        rows = [i for i, c in enumerate(self.chunks) if c.path == path]
        return [{"kind": c.kind, "name": c.qualified_name, "start": c.start_line, "end": c.end_line, "code": c.code}
                for c in best_matches([self.chunks[i] for i in rows], scores[rows])]

    def ranked_functions(self, query_vector: np.ndarray, leave_out: frozenset = frozenset()) -> tuple[list, list[str]]:
        """Functions in search order and the code of the top ones: the input the investigator was evaluated with."""
        scores = self.vectors.rows([c.content_hash for c in self.chunks]) @ query_vector
        return function_candidates(self.chunks, scores, leave_out)

    def investigate(self, llm: LLM, text: str, embed: Callable[[str], np.ndarray]) -> Iterator[dict]:
        """Yields each step of the workflow as it starts, then the result."""
        workflow = build_workflow(lambda query, leave_out: self.ranked_functions(embed(query), leave_out), llm)
        state = {}
        for kind, value in workflow.stream({"repo": self.repo, "text": text}, stream_mode=["custom", "values"]):
            if kind == "custom":
                yield value
            else:
                state = value
        yield {"result": {"missing": state["missing"], "picks": [
            {"path": p["path"], "name": p["function"], "search_rank": p["search_rank"], "reason": p["reason"],
             "quote": p["quote"], **self._definition(p["path"], p["function"], p["quote"])} for p in state["picks"]]}}

    def _definition(self, path: str, name: str, quote: str) -> dict:
        """Lines and code of a function. Of several with one name, such as a property's getter and setter,
        the one holding the quote."""
        definitions: list[list[Chunk]] = []
        for c in self.chunks:
            if (c.path, c.qualified_name) == (path, name) and c.kind in FUNCTION_KINDS:
                if c.part == 0 or not definitions:
                    definitions.append([])
                definitions[-1].append(c)
        views = []
        for parts in definitions:
            code = "\n".join(c.code for c in parts)
            views.append({"kind": parts[0].kind, "start": parts[0].start_line, "end": parts[-1].end_line, "code": code,
                          "quote_lines": quote_lines(quote, code)})
        return next((v for v in views if v["quote_lines"]), views[0])
