import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from bugloc.chunking import chunk_source
from bugloc.data import RECENT, ROOT
from bugloc.demo import app as demo
from bugloc.demo.index import INDEX_DIR, REPOS, DemoIndex
from bugloc.embed import Matrix
from bugloc.functions import best_matches
from bugloc.investigate import prompt_input
from bugloc.llm import SpendingCap


@pytest.fixture
def client(monkeypatch):
    """A two-file repo where the query vector points at b.py and the words point at a.py."""
    files = {("a.py", ""): chunk_source("a.py", "def parse_date(x):\n    return x"),
             ("b.py", ""): chunk_source("b.py", "class Clock:\n    def tick(self):\n        return 1")}
    chunks = [c for f in files.values() for c in f]
    values = np.array([[1.0, 0.0] if c.path == "b.py" else [0.0, 1.0] for c in chunks], dtype=np.float32)
    index = DemoIndex("o/r", "c" * 40, "2026-01-01", files, Matrix({c.content_hash: i for i, c in enumerate(chunks)}, values))
    monkeypatch.setattr(demo, "indexes", {"o/r": index})
    monkeypatch.setattr(demo, "examples", {"e": {"repo": "o/r", "gold": ["a.py"], "functions": [["a.py", "parse_date"]], "fix_commit": "f", "url": "u", "problem_statement": "t"}})
    monkeypatch.setattr(demo, "embed_query", lambda text, before_send=None: np.array([1.0, 0.0], dtype=np.float32))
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
    def fail(text, before_send=None):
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
    assert client.get("/api/examples/e/fix").json()["functions"] == [["a.py", "parse_date"]]
    assert client.get("/api/examples/nope/fix").status_code == 404


class FakeLLM:
    def __init__(self, picks=(), missing="", error=None):
        self.answer, self.error, self.inputs = {"picks": list(picks), "missing": missing}, error, []

    def ask_all(self, instructions, texts, name, schema, effort):
        self.inputs += texts
        assert effort == "medium"
        if self.error:
            raise self.error
        return [self.answer for _ in texts]


def events(response):
    return [json.loads(line) for line in response.text.splitlines()]


def test_investigate_returns_the_quoted_lines(client, monkeypatch):
    fake = FakeLLM([{"candidate": 2, "reason": "r", "quote": "return x"}, {"candidate": 1, "reason": "r", "quote": "invented"}])
    monkeypatch.setattr(demo, "LLM", lambda **options: fake)
    monkeypatch.setattr(fake, "ask", lambda *args: fake.answer, raising=False)  # asked again about the invented quote
    *steps, last = events(client.post("/api/investigate", json={"repo": "o/r", "text": "parse_date fails"}))
    assert [s["step"] for s in steps] == ["search", "investigate", "check_quotes", "ask_again", "check_quotes"]
    first, second = last["result"]["picks"]
    assert (first["path"], first["name"], first["search_rank"], first["start"], first["quote_lines"]) == ("a.py", "parse_date", 2, 1, [1, 1])
    assert second["name"] == "Clock.tick" and second["quote_lines"] is None


@pytest.mark.parametrize("error,words", [(SpendingCap("x"), "spending cap"), (SystemExit("x"), "key"), (RuntimeError("secret"), "didn't answer")])
def test_investigate_failures_are_explained_without_details(client, monkeypatch, error, words):
    monkeypatch.setattr(demo, "LLM", lambda **options: FakeLLM(error=error))
    r = client.post("/api/investigate", json={"repo": "o/r", "text": "a"})
    assert words in events(r)[-1]["error"] and "secret" not in r.text


def test_investigate_rejects_unknown_repositories(client):
    assert client.post("/api/investigate", json={"repo": "../x", "text": "a"}).status_code == 404


def test_a_property_shows_the_definition_holding_the_quote():
    source = "class A:\n    @property\n    def x(self):\n        return 1\n    @x.setter\n    def x(self, v):\n        self.v = v\n"
    files = {("m.py", ""): chunk_source("m.py", source)}
    index = DemoIndex("o/r", "c", "d", files, None)
    d = index._definition("m.py", "A.x", "self.v = v")
    assert (d["start"], d["end"], d["quote_lines"]) == (5, 7, (2, 2))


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


@pytest.mark.skipif(not (INDEX_DIR / "django__django.npy").exists(), reason="needs `bugloc demo-index`")
def test_demo_sends_the_llm_what_was_evaluated():
    from bugloc.embed import VectorStore
    from bugloc.investigate import recent_function_gold, with_candidates
    indexes = {repo: DemoIndex.load(repo) for repo in REPOS}
    issues = [i for i in recent_function_gold() if i["repo"] in REPOS and i["commit"] == indexes[i["repo"]].commit]
    assert len(issues) == len(REPOS)
    for issue in with_candidates(issues):
        order, code = indexes[issue["repo"]].ranked_functions(VectorStore().queries([issue["text"]])[0])
        assert prompt_input({**issue, "order": order, "code": code}) == prompt_input(issue)
