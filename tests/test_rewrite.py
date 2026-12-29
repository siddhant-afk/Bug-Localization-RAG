import json

import httpx
import numpy as np
import pytest

from bugloc import llm
from bugloc.functions import names_a_function
from bugloc.rewrite import combine, decide, searches

SCHEMA = {"type": "object"}


def reply(answer, output_tokens=100, status="completed"):
    return httpx.Response(200, json={
        "status": status, "usage": {"input_tokens": 1000, "output_tokens": output_tokens},
        "output": [{"type": "reasoning"}, {"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}]})


def make(tmp_path, handler):
    return llm.LLM(tmp_path / "c.sqlite", httpx.Client(transport=httpx.MockTransport(handler)))


def test_answers_are_cached_and_costed(tmp_path):
    calls = []
    client = make(tmp_path, lambda r: calls.append(json.loads(r.content)) or reply({"a": 1}))
    assert client.ask("i", "t", "n", SCHEMA) == client.ask("i", "t", "n", SCHEMA) == {"a": 1}
    assert len(calls) == 1 and calls[0]["text"]["format"]["strict"] and calls[0]["store"] is False
    assert client.spent() == pytest.approx((1000 * 0.10 + 100 * 0.50) / 1e6)
    client.ask("i", "other", "n", SCHEMA)
    assert len(calls) == 2


def test_equal_requests_in_one_batch_are_sent_once(tmp_path):
    calls = []
    client = make(tmp_path, lambda r: calls.append(1) or reply({"n": len(calls)}))
    assert client.ask_all("i", ["t", "u", "t"], "n", SCHEMA)[0] == client.ask("i", "t", "n", SCHEMA)
    assert len(calls) == 2


def test_a_tighter_limit_also_blocks(tmp_path):
    client = make(tmp_path, lambda r: reply({"n": 1}))
    client.max_spend = 0.001
    with pytest.raises(llm.SpendingCap):
        client.ask("i", "t", "n", SCHEMA)


def test_cap_blocks_the_call_before_it_is_sent(tmp_path, monkeypatch):
    calls = []
    client = make(tmp_path, lambda r: calls.append(1) or reply({}))
    monkeypatch.setattr(llm, "MAX_SPEND", 0.001)
    with pytest.raises(llm.SpendingCap):
        client.ask("i", "t", "n", SCHEMA)
    assert not calls


def test_incomplete_answers_are_paid_for_but_not_cached(tmp_path):
    client = make(tmp_path, lambda r: reply({}, status="incomplete"))
    with pytest.raises(RuntimeError, match="Incomplete"):
        client.ask("i", "t", "n", SCHEMA)
    assert client.spent() > 0 and client.reserved == pytest.approx(0)
    assert client.db.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 0


def test_a_timeout_counts_as_the_worst_case_cost(tmp_path):
    def slow(request):
        raise httpx.ReadTimeout("slow")
    client = make(tmp_path, slow)
    with pytest.raises(httpx.ReadTimeout):
        client.ask("i", "t", "n", SCHEMA)
    assert client.spent() >= llm.MAX_OUTPUT_TOKENS * llm.PRICE["output"] / 1e6


def test_errors_do_not_show_the_server_message(tmp_path):
    client = make(tmp_path, lambda r: httpx.Response(401, json={"error": {"code": "invalid_api_key", "message": "bad sk-abc"}}))
    with pytest.raises(RuntimeError, match="invalid_api_key") as e:
        client.ask("i", "t", "n", SCHEMA)
    assert "sk-abc" not in str(e.value)


def test_searches_picks_parts_and_skips_blanks():
    r = {"symptom": " s ", "queries": ["a", " ", "b", "c"], "sketch": "def f(): ..."}
    assert searches(r, ("symptom", "queries")) == [("query", "s"), ("query", "a"), ("query", "b")]
    assert searches(r, ("sketch",)) == [("document", "def f(): ...")]


def test_combine_keeps_half_the_original():
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    assert combine(a, []) is a
    np.testing.assert_allclose(combine(a, [b, b, b]), [2 ** -0.5, 2 ** -0.5])


def test_decision_rule():
    base, named = [2] * 50 + [1] * 50, [False] * 50 + [True] * 50
    assert decide(base, [1] * 100, named)["keep"]
    assert not decide(base, base, named)["keep"]
    assert not decide(base, [1] * 50 + [1] * 49 + [9], named)["keep"]  # named Hit@5 falls 2 points


def test_names_a_function():
    assert names_a_function({"text": "calling get_foo fails", "functions": {("a.py", "A.get_foo")}})
    assert not names_a_function({"text": "it fails", "functions": {("a.py", "A.get_foo")}})
