import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from bugloc.chunking import chunk_source
from bugloc.data import RECENT, ROOT
from bugloc.demo import app as demo
from bugloc.demo.index import INDEX_DIR, REPOS, DemoIndex, best_matches
from bugloc.embed import Matrix


@pytest.fixture
def client(monkeypatch):
    """A two-file repo where the query vector points at b.py and the words point at a.py."""
    files = {("a.py", ""): chunk_source("a.py", "def parse_date(x):\n    return x"),
             ("b.py", ""): chunk_source("b.py", "class Clock:\n    def tick(self):\n        return 1")}
    chunks = [c for f in files.values() for c in f]
    values = np.array([[1.0, 0.0] if c.path == "b.py" else [0.0, 1.0] for c in chunks], dtype=np.float32)
    index = DemoIndex("o/r", "c" * 40, "2026-01-01", files, Matrix({c.content_hash: i for i, c in enumerate(chunks)}, values))
    monkeypatch.setattr(demo, "indexes", {"o/r": index})
    monkeypatch.setattr(demo, "examples", {"e": {"repo": "o/r", "gold": ["a.py"], "fix_commit": "f", "url": "u", "problem_statement": "t"}})
    monkeypatch.setattr(demo, "embed_query", lambda text: np.array([1.0, 0.0], dtype=np.float32))
    return TestClient(demo.app)  # not entered, so the real indexes aren't loaded


def test_search_ranks_files_and_cites_lines(client):
    r = client.post("/api/search", json={"repo": "o/r", "text": "parse_date fails"}).json()
    assert [f["path"] for f in r["dense"]] == ["b.py", "a.py"]
    assert [f["path"] for f in r["bm25"]] == ["a.py"]  # b.py shares no words with the issue
    assert r["dense"][0]["ranks"] == {"dense": 1, "bm25": None}
    match = r["bm25"][0]["matches"][0]
    assert (match["name"], match["start"], match["end"]) == ("parse_date", 1, 2)


def test_functions_are_listed_before_class_and_module_code():
    chunks = chunk_source("m.py", "import os\n\nclass A:\n    def low(self): pass\n    def high(self): pass\n")
    scores = np.array([{"A.low": 0.1, "A.high": 0.5, "A": 0.9, "<module>": 0.8}[c.qualified_name] for c in chunks])
    assert [c.qualified_name for c in best_matches(chunks, scores)] == ["A.high", "A.low", "A"]


def test_falls_back_to_keywords_without_leaking_the_error(client, monkeypatch):
    def fail(text):
        raise RuntimeError("secret detail")
    monkeypatch.setattr(demo, "embed_query", fail)
    r = client.post("/api/search", json={"repo": "o/r", "text": "parse_date"})
    assert r.status_code == 200 and r.json()["dense"] is None and r.json()["bm25"]
    assert r.json()["warning"] and "secret" not in r.text


@pytest.mark.parametrize("body,status", [
    ({"repo": "o/r", "text": "   "}, 422), ({"repo": "o/r", "text": "x" * 20_001}, 422), ({"repo": "../x", "text": "a"}, 404)])
def test_rejects_bad_input(client, body, status):
    assert client.post("/api/search", json=body).status_code == status


def test_fix_is_separate_from_the_example_list(client):
    assert "a.py" not in client.get("/api/repos").text
    assert client.get("/api/examples/e/fix").json()["files"] == ["a.py"]
    assert client.get("/api/examples/nope/fix").status_code == 404


def test_other_hostnames_are_refused(client):
    assert client.get("/api/repos", headers={"Host": "evil.example"}).status_code == 400


@pytest.mark.skipif(not (INDEX_DIR / "django__django.npy").exists(), reason="needs `bugloc demo-index`")
def test_demo_matches_the_final_evaluation():
    from bugloc.embed import VectorStore
    scored = json.loads((ROOT / "results" / "recent" / "issues.json").read_text())
    checked = 0
    for repo in REPOS:
        index = DemoIndex.load(repo)
        for issue in json.loads(RECENT.read_text()):
            if issue["repo"] == repo and issue["base_commit"] == index.commit:
                text = issue["problem_statement"]
                found = index.search(text, VectorStore().queries([text])[0])
                for system in ("dense", "bm25"):
                    expected = next(r["top"] for r in scored[system] if r["instance_id"] == issue["instance_id"])
                    assert [f["path"] for f in found[system]] == expected
                checked += 1
    assert checked == len(REPOS)
