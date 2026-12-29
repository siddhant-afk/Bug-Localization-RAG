from collections import Counter

import numpy as np
import pytest

from bugloc.chunking import MAX_CHARS, chunk_source
from bugloc.data import gold_files
from bugloc.metrics import gold_rank, paired_bootstrap, summarize
from bugloc.retrieve import BM25Query, ranks, rrf, to_files, tokenize
from bugloc.snapshots import is_test_file

SOURCE = '''"""Doc."""
import os

@decorated
def top(a):
    def nested():
        return 1
    return nested

class Outer(Base):
    """Class doc."""
    attr = 1

    @property
    def method(self,
               x):
        return self.secret

    class Inner:
        def deep(self): return 2

if os.name:
    def conditional():
        pass
'''


def by_name(source):
    return {(c.kind, c.qualified_name): c for c in chunk_source("pkg/m.py", source)}


def test_chunk_kinds_and_contents():
    c = by_name(SOURCE)
    assert set(c) == {("function", "top"), ("method", "Outer.method"), ("class", "Outer"), ("class", "Outer.Inner"),
                      ("method", "Outer.Inner.deep"), ("function", "conditional"), ("module", "<module>")}
    top = c["function", "top"]
    assert top.code.startswith("@decorated") and "nested" in top.code
    assert (top.start_line, top.end_line) == (4, 8)
    outer = c["class", "Outer"].code
    assert "attr = 1" in outer and "x):" in outer and "secret" not in outer and "Inner" not in outer
    module = c["module", "<module>"].code
    assert "import os" in module and "top" not in module and "Outer" not in module


def test_long_function_splits_without_losing_lines():
    body = "\n".join(f"    value_{i} = {i}" for i in range(1000))
    parts = [c for c in chunk_source("m.py", "def f():\n" + body) if c.kind == "function"]
    assert [c.part for c in parts] == list(range(len(parts))) and len(parts) > 1
    assert "\n".join(c.code for c in parts) == "def f():\n" + body
    assert all(len(c.code) <= MAX_CHARS for c in parts)


def test_broken_source_still_searchable_and_hash_tracks_content():
    assert chunk_source("m.py", "print 'py2'\ndef f(:\n  x")
    assert chunk_source("m.py", "") == []
    a, b = chunk_source("m.py", "x = 1")[0], chunk_source("n.py", "x = 1")[0]
    assert a.content_hash != b.content_hash
    assert a.content_hash == chunk_source("m.py", "x = 1")[0].content_hash


def test_gold_files_ignores_new_and_non_python():
    patch = ("diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y\n"
             "diff --git a/n.py b/n.py\n--- /dev/null\n+++ b/n.py\n@@ -0,0 +1 @@\n+y\n"
             "diff --git a/r.rst b/r.rst\n--- a/r.rst\n+++ b/r.rst\n@@ -1 +1 @@\n-x\n+y\n")
    assert gold_files(patch) == {"a.py"}


def test_test_file_filter():
    assert all(map(is_test_file, ["a/tests/x.py", "test_a.py", "a/b_test.py", "conftest.py"]))
    assert not any(map(is_test_file, ["django/test/client.py", "src/_pytest/python.py", "a/testing.py"]))


def test_gold_rank():
    scores = {"a": 3.0, "b": 2.0, "c": 2.0, "d": 1.0}
    assert gold_rank(scores, frozenset({"a"})) == 1
    assert gold_rank(scores, frozenset({"b"})) == 3  # the tie counts against us
    assert gold_rank(scores, frozenset({"b", "c"})) == 2
    assert gold_rank(scores, frozenset({"missing"})) is None


def test_summary_and_bootstrap():
    s = summarize([1, 5, 11, None])
    assert (s["hit@1"], s["hit@5"], s["hit@10"]) == (0.25, 0.5, 0.5)
    assert s["mrr"] == pytest.approx((1 + 1 / 5 + 1 / 11) / 4)
    d = paired_bootstrap([1] * 20, [6] * 20, "hit@5")
    assert (d["diff"], d["low"], d["high"]) == (1, 1, 1)


def test_tokenize():
    assert tokenize("QuerySet.get_foo") == ["queryset", "query", "set", "get_foo", "get", "foo"]
    assert tokenize("the HTTPServer") == ["httpserver", "http", "server"]


@pytest.mark.parametrize("k1,b", [(1.5, 0.75), (0.9, 0.4)])
def test_bm25_matches_reference_library(k1, b):
    import bm25s
    texts = ["alpha beta beta gamma", "beta delta", "gamma gamma alpha epsilon zeta", "eta theta"]
    docs = [tokenize(t) for t in texts]
    reference = bm25s.BM25(method="lucene", k1=k1, b=b)
    reference.index(docs, show_progress=False)
    ours = BM25Query("alpha beta gamma", [Counter(d) for d in docs], np.array([len(d) for d in docs]))
    np.testing.assert_allclose(ours.scores(k1, b), reference.get_scores(["alpha", "beta", "gamma"]), rtol=1e-4)


def test_aggregation_and_fusion():
    scores, ids = np.array([1.0, 5, 2, 3, 4]), np.array([0, 1, 0, 0, 0])
    assert to_files(scores, ids, 2, "max").tolist() == [4, 5]
    assert to_files(scores, ids, 2, "top3").tolist() == [9, 5]
    assert ranks(np.array([3.0, 1, 3, 0])).tolist() == [2, 3, 2, 4]
    fused = rrf(np.array([2.0, 1, 0]), np.array([0.1, 0.9, 0.5]), 60, 0.5)
    assert fused.argmax() == 1
    assert fused[2] == pytest.approx(0.5 / 62)
