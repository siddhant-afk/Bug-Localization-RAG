import numpy as np
import pytest

from bugloc import embed


def test_store_round_trip_order_and_missing(tmp_path):
    store = embed.VectorStore(tmp_path / "v.sqlite")
    vectors = np.random.default_rng(0).normal(size=(3, embed.DIM)).astype(np.float32)
    store.add("document", ["a", "b", "c"], vectors, 42)
    got = store.get("document", ["c", "a"])
    want = vectors[[2, 0]] / np.linalg.norm(vectors[[2, 0]], axis=1, keepdims=True)
    np.testing.assert_allclose(got, want, atol=1e-3)
    assert store.tokens_used() == 42 and store.have("query") == set()
    with pytest.raises(RuntimeError, match="Missing"):
        store.get("query", ["a"])


def test_batches_respect_limits():
    items = [(str(i), "x", 30_000) for i in range(5)]
    assert [len(b) for b in embed.batches(items)] == [2, 2, 1]
    assert [len(b) for b in embed.batches([(str(i), "x", 1) for i in range(1001)])] == [500, 500, 1]


def test_request_retries_rate_limits_and_restores_order(monkeypatch):
    import httpx
    monkeypatch.setattr(embed.time, "sleep", lambda s: None)
    replies = [httpx.Response(429), httpx.Response(200, json={
        "data": [{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}], "usage": {"total_tokens": 7}})]
    client = httpx.Client(transport=httpx.MockTransport(lambda request: replies.pop(0)))
    vectors, tokens = embed._request(client, "document", ["a", "b"])
    assert vectors.tolist() == [[1.0], [2.0]] and tokens == 7
