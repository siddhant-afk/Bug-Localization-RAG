"""Load SWE-bench issues and the files their merged fixes changed."""
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
STATE = Path(os.environ.get("BUGLOC_STATE", DATA))  # caches and spending records
RECENT = ROOT / "benchmarks" / "recent.json"
FRESH = ROOT / "benchmarks" / "fresh.json"
COLLECTED = {"recent": RECENT, "fresh": FRESH}
HELD_OUT = ("test", "recent")

# split -> (dataset, pinned revision, file)
SOURCES = {
    "dev": ("princeton-nlp/SWE-bench", "e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6", "data/dev-00000-of-00001.parquet"),
    "lite-dev": ("princeton-nlp/SWE-bench_Lite", "6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2", "data/dev-00000-of-00001.parquet"),
    "test": ("princeton-nlp/SWE-bench_Lite", "6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2", "data/test-00000-of-00001.parquet"),
}


@dataclass(frozen=True)
class Issue:
    instance_id: str
    repo: str
    commit: str
    text: str
    gold: frozenset[str] | None  # None when gold was deliberately not loaded


def gold_files(patch: str) -> frozenset[str]:
    """Python files that existed before the fix and were changed by it."""
    return frozenset(re.findall(r"^--- a/(\S+\.py)\n\+\+\+ ", patch, re.M))


def _rows(split: str, columns: list[str]) -> list[dict]:
    repo, revision, name = SOURCES[split]
    path = hf_hub_download(repo, name, repo_type="dataset", revision=revision, token=False, cache_dir=DATA / "hf")
    return pq.read_table(path, columns=columns).to_pylist()


def load_issues(split: str, *, unlock_gold: bool = False) -> list[Issue]:
    """Held-out issues come back without gold unless the final evaluation unlocks it."""
    with_gold = split not in (*HELD_OUT, "fresh") or unlock_gold
    if split in COLLECTED:
        return [Issue(r["instance_id"], r["repo"], r["base_commit"], r["problem_statement"],
                      frozenset(r["gold"]) if with_gold else None) for r in json.loads(COLLECTED[split].read_text())]
    columns = ["instance_id", "repo", "base_commit", "problem_statement"] + (["patch"] if with_gold else [])
    return [
        Issue(r["instance_id"], r["repo"], r["base_commit"], r["problem_statement"],
              gold_files(r["patch"]) if with_gold else None)
        for r in _rows(split, columns)
    ]


def lite_dev_ids() -> set[str]:
    return {r["instance_id"] for r in _rows("lite-dev", ["instance_id"])}
