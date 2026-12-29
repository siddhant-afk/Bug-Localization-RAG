import json

import httpx

from bugloc import llm
from bugloc.investigate import decide, first_gold, investigate, prompt_input, quote_is_real, quote_lines, reorder, valid_picks

ISSUE = {"repo": "o/r", "text": "it breaks", "order": [("a.py", "f"), ("a.py", "g"), ("b.py", "h")],
         "code": ["def f():\n    return 1", "def g():\n    return  2", "def h():\n    pass"]}


def test_reorder_puts_picks_first_and_loses_nothing():
    order = ["a", "b", "c", "d"]
    assert reorder(order, [{"candidate": 3}, {"candidate": 1}]) == ["c", "a", "b", "d"]
    assert reorder(order, []) == order


def test_valid_picks_drops_unknown_and_repeated_numbers():
    picks = [{"candidate": n} for n in (0, 2, 2, 21, 1, 3, 4, 5, 6)]
    assert [p["candidate"] for p in valid_picks({"picks": picks}, 20)] == [2, 1, 3, 4, 5]


def test_quotes_must_come_from_the_code():
    assert quote_is_real("return 2", ISSUE["code"][1])  # spacing may differ
    assert not quote_is_real("return 3", ISSUE["code"][1])
    assert not quote_is_real("  ", ISSUE["code"][1])


def test_quote_lines():
    code = "def f(a,\n      b):\n    return a"
    assert quote_lines("return  a", code) == (2, 2)
    assert quote_lines("def f(a, b):", code) == (0, 1)
    assert quote_lines("nope", code) is None


def test_first_gold():
    assert first_gold(["a", "b"], {"b"}) == 2 and first_gold(["a"], {"z"}) is None


def test_names_only_input_has_no_code():
    assert "return 1" in prompt_input(ISSUE) and "return 1" not in prompt_input(ISSUE, with_code=False)
    assert "b.py :: h" in prompt_input(ISSUE, with_code=False)


def test_decision_rule():
    assert decide([2] * 100, [1] * 100)["keep"]
    assert not decide([1] * 100, [1] * 100)["keep"]
    assert not decide([2] * 100, [1] * 98 + [9] * 2)["keep"]  # Hit@5 falls 2 points


def test_investigate_labels_picks_and_checks_quotes(tmp_path):
    answer = {"picks": [{"candidate": 2, "reason": "r", "quote": "return 2"}, {"candidate": 3, "reason": "r", "quote": "made up"}], "missing": ""}
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "completed", "usage": {"input_tokens": 1, "output_tokens": 1}, "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}]})

    client = llm.LLM(tmp_path / "c.sqlite", httpx.Client(transport=httpx.MockTransport(handler)))
    [result] = investigate(client, [ISSUE], "medium")
    assert [(p["path"], p["function"], p["quote_found"]) for p in result["picks"]] == [("a.py", "g", True), ("b.py", "h", False)]
    assert sent[0]["reasoning"] == {"effort": "medium"}
