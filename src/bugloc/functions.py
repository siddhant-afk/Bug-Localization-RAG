"""Function-level accuracy on the dev split.

A gold function existed before the fix and had non-blank lines removed from it or added to it. Functions are
identified by (path, qualified name); nested functions count as part of the function around them, as in the index.
Fixes that only touch class or module level code, or only add new functions, have no gold function and are left out.
"""
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .chunking import FUNCTION_KINDS, Chunk, chunk_source
from .data import _rows
from .evaluate import WORKERS, Scorer, key, term_counters
from .metrics import gold_rank
from .retrieve import ranks, rrf
from .snapshots import RepoIndex, _git, ensure_clone

MAX_FILES, MAX_MATCHES = 10, 3  # what the demo shows: files, and matches in each
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def file_patches(patch: str) -> dict[str, list[str]]:
    """Hunk lines for each existing Python file in a patch, keyed by its old path."""
    out = {}
    for section in re.split(r"^(?=diff --git )", patch, flags=re.M):
        m = re.search(r"^--- a/(\S+\.py)\n\+\+\+ [^\n]*\n", section, re.M)
        if m:
            out[m[1]] = section[m.end():].split("\n")
    return out


def _hunks(lines: list[str]):
    """(expected 0-based start, signed lines) for each hunk."""
    i = 0
    while i < len(lines):
        m = _HUNK.match(lines[i])
        i += 1
        if not m:
            continue
        old_left, new_left = int(m[2] or 1), int(m[4] or 1)
        start, body = int(m[1]) - (1 if old_left else 0), []
        while old_left or new_left:
            sign, text = lines[i][:1], lines[i][1:]
            i += 1
            if sign == "\\":  # "No newline at end of file"
                continue
            old_left -= sign != "+"
            new_left -= sign != "-"
            body.append((sign, text))
        yield start, body


def apply_hunks(source: str, hunk_lines: list[str]) -> tuple[str, set[int], set[int]]:
    """Fixed source, plus the 1-based non-blank line numbers removed from the old file and added to the new one.

    Like `git apply`, a hunk may land a few lines away from its stated position, but must match exactly.
    """
    old, new = source.split("\n"), []
    removed, added = set(), set()
    position = shift = 0  # position is the number of old lines consumed
    for start, body in _hunks(hunk_lines):
        want = [text for sign, text in body if sign != "+"]
        places = [n for n in range(position, len(old) - len(want) + 1) if old[n:n + len(want)] == want]
        if not places:
            raise ValueError(f"Patch doesn't match the source near line {start + 1}")
        at = min(places, key=lambda n: abs(n - start - shift))
        shift = at - start
        new += old[position:at]
        position = at
        for sign, text in body:
            if sign != "+":
                position += 1
            if sign != "-":
                new.append(text)
            if text.strip():
                if sign == "-":
                    removed.add(position)
                elif sign == "+":
                    added.add(len(new))
    return "\n".join(new + old[position:]), removed, added


def changed_functions(path: str, source: str, hunk_lines: list[str]) -> set[tuple[str, str]]:
    fixed, removed, added = apply_hunks(source, hunk_lines)

    def spans(text):
        return [(c.start_line, c.end_line, c.qualified_name) for c in chunk_source(path, text) if c.kind in FUNCTION_KINDS]

    def touched(text_spans, lines):
        return {name for start, end, name in text_spans if any(start <= n <= end for n in lines)}

    before = spans(source)
    existing = {name for _, _, name in before}
    return {(path, name) for name in touched(before, removed) | (touched(spans(fixed), added) & existing)}


def dev_function_gold() -> list[dict]:
    """Dev issues with their gold files and functions."""
    out = []
    for r in _rows("dev", ["instance_id", "repo", "base_commit", "problem_statement", "patch"]):
        patches = file_patches(r["patch"])
        if not patches:
            continue
        gold = set()
        git_dir = ensure_clone(r["repo"])
        for path, hunks in patches.items():
            source = _git(git_dir, "show", f"{r['base_commit']}:{path}").decode("utf-8", errors="replace")
            gold |= changed_functions(path, source, hunks)
        out.append({"instance_id": r["instance_id"], "repo": r["repo"], "commit": r["base_commit"],
                    "text": r["problem_statement"], "files": set(patches), "functions": gold})
    return out


def names_a_function(issue: dict) -> bool:
    """Whether the issue text contains the name of a function its fix changed."""
    return any(name.split(".")[-1] in issue["text"] for _, name in issue["functions"])


def best_matches(chunks: list[Chunk], scores: np.ndarray) -> list[Chunk]:
    """The chunks to show for one file: its best functions, then class or top-level code if there's room."""
    order = sorted(range(len(chunks)), key=lambda i: (chunks[i].kind not in FUNCTION_KINDS, -scores[i], i))
    matches: dict[str, Chunk] = {}
    for i in order:
        if len(matches) < MAX_MATCHES:
            matches.setdefault(chunks[i].qualified_name, chunks[i])
    return list(matches.values())


def _demo_view(chunks: list, scores: np.ndarray) -> list[list[tuple[str, str]]]:
    """(path, qualified name) of what the demo shows, per file."""
    rows = defaultdict(list)
    for i, c in enumerate(chunks):
        rows[c.path].append(i)
    files = sorted(rows, key=lambda p: (-scores[rows[p]].max(), p))[:MAX_FILES]
    return [[(p, c.qualified_name) for c in best_matches([chunks[i] for i in rows[p]], scores[rows[p]])] for p in files]


def _demo_hits(shown: list[list[tuple[str, str]]], gold: set) -> dict[str, bool | None]:
    holders = [f for f in shown if f[0][0] in {path for path, _ in gold}]
    return {"first_match_of_first_file": shown[0][0] in gold,
            "listed_under_first_file": any(m in gold for m in shown[0]),
            "listed_anywhere": any(m in gold for f in shown for m in f),
            "listed_when_file_is_shown": any(m in gold for f in holders for m in f) if holders else None}


def _run_repo(repo: str, issues: list[dict], configs: list[dict]) -> list[dict]:
    from .embed import VectorStore
    index, store = RepoIndex(repo), VectorStore()
    vectors = store.repo_matrix(index, [i["commit"] for i in issues])
    queries = [i["query"] if "query" in i else store.queries([i["text"]])[0] for i in issues]
    counters = term_counters(index.files)
    records = []
    for issue, query in zip(issues, queries):
        entries = index.snapshot(issue["commit"])
        chunks = [c for e in entries for c in index.files[e]]
        scorer = Scorer(issue["text"], entries, index.files, counters, vectors, query)
        rows = [i for i, c in enumerate(chunks) if c.kind in FUNCTION_KINDS]
        ids: dict[tuple[str, str], int] = {}
        owner = np.array([ids.setdefault((chunks[i].path, chunks[i].qualified_name), len(ids)) for i in rows])
        names = list(ids)

        def best(chunk_scores):  # a function scores as its best part
            out = np.full(len(names), -np.inf)
            np.maximum.at(out, owner, chunk_scores[rows])
            return out

        dense = best(scorer.dense_chunks())
        shown = _demo_view(chunks, scorer.dense_chunks())
        for config in configs:
            if config["system"] == "dense":
                scores = dense
            else:
                scores = best(scorer.bm25_units(config if config["system"] == "bm25" else config["bm25"]))
                if config["system"] == "hybrid":
                    scores = rrf(scores, dense, config["rrf_k"], config["dense_weight"])
            keep = scores > 0 if config["system"] == "bm25" else np.ones(len(names), bool)
            found = {n: float(s) for n, s, k in zip(names, scores, keep) if k}
            position = dict(zip(names, ranks(scores).tolist()))
            top = sorted(found, key=lambda n: (-found[n], n))[:10]
            records.append({
                "instance_id": issue["instance_id"], "config": key(config),
                "rank": gold_rank(found, frozenset(issue["functions"])),
                "found_in_top_10": sum(position[g] <= 10 and g in found for g in issue["functions"]),
                "gold": sorted(map(list, issue["functions"])), "top": [list(n) for n in top],
                "candidates": len(names), "demo": _demo_hits(shown, issue["functions"])})
    return records


def run(issues: list[dict], configs: list[dict]) -> dict[str, dict[str, dict]]:
    """config key -> instance_id -> record."""
    by_repo = defaultdict(list)
    for issue in issues:
        by_repo[issue["repo"]].append(issue)
    out: dict[str, dict[str, dict]] = {key(c): {} for c in configs}
    with ProcessPoolExecutor(WORKERS) as pool:
        for job in [pool.submit(_run_repo, r, i, configs) for r, i in by_repo.items()]:
            for record in job.result():
                out[record["config"]][record["instance_id"]] = record
    return out
