import pytest

from bugloc.graph import build, decide, final_order
from bugloc.llm import SpendingCap

FIRST = [("a.py", f"f{n}") for n in range(25)]


def search(text, leave_out):
    order = [f for f in (FIRST if text == "issue" else FIRST[::-1]) if f not in leave_out]
    return order, [f"def {name}():\n    return '{name}'" for _, name in order[:20]]


class FakeLLM:
    """Gives scripted answers in order and records what it was sent."""
    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []

    def ask(self, instructions, text, name, schema, effort):
        self.sent.append(text)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def ask_all(self, instructions, texts, name, schema, effort):
        return [self.ask(instructions, t, name, schema, effort) for t in texts]


def answer(candidate=None, quote=None, missing=""):
    return {"picks": [{"candidate": candidate, "reason": "r", "quote": quote}] if candidate else [], "missing": missing}


def run(llm, extra_steps=True):
    steps, result = [], None
    for kind, value in build(search, llm, extra_steps).stream({"repo": "o/r", "text": "issue"}, stream_mode=["custom", "values"]):
        if kind == "custom":
            steps.append(value["step"])
        else:
            result = value
    return steps, result


def test_a_good_answer_takes_the_single_pass():
    steps, result = run(FakeLLM(answer(3, "return 'f2'")))
    assert steps == ["search", "investigate", "check_quotes"]
    assert final_order(result)[:3] == [("a.py", "f2"), ("a.py", "f0"), ("a.py", "f1")] and len(final_order(result)) == 25
    assert result["picks"][0]["search_rank"] == 3


def test_a_made_up_quote_is_asked_about_once():
    llm = FakeLLM(answer(3, "made up"), answer(4, "still made up"))
    steps, result = run(llm)
    assert steps == ["search", "investigate", "check_quotes", "ask_again", "check_quotes"]
    assert "candidate 3: made up" in llm.sent[1]
    assert result["picks"][0]["function"] == "f3" and not result["picks"][0]["quote_found"]


def test_nothing_fits_searches_again_among_functions_not_seen_yet():
    llm = FakeLLM(answer(1, "return 'f0'", missing="code that parses"), answer(2, "return 'f23'"))
    steps, result = run(llm)
    assert steps == ["search", "investigate", "check_quotes", "search_again", "investigate", "check_quotes"]
    assert "f0()" not in llm.sent[1] and "f24()" in llm.sent[1]
    assert [(p["function"], p["search_rank"]) for p in result["picks"]] == [("f23", 24), ("f0", 1)]  # newer first
    assert result["missing"] == ""


def test_a_second_miss_keeps_the_earlier_picks_first_and_stops():
    llm = FakeLLM(answer(1, "return 'f0'", missing="x"), answer(1, "return 'f24'", missing="y"))
    steps, result = run(llm)
    assert steps.count("search_again") == 1 and [p["function"] for p in result["picks"]] == ["f0", "f24"]
    assert result["missing"] == "y"


def test_extra_steps_can_be_turned_off():
    steps, result = run(FakeLLM(answer(1, "made up", missing="x")), extra_steps=False)
    assert steps == ["search", "investigate", "check_quotes"] and result["missing"] == "x"


@pytest.mark.parametrize("error", [SpendingCap("x"), SystemExit("x"), RuntimeError("x")])
def test_errors_reach_the_caller(error):
    with pytest.raises(type(error)):
        run(FakeLLM(error))


def test_extra_steps_are_kept_only_if_neither_metric_drops():
    assert decide([1, 9], [1, 9])["keep"] and decide([1, 9], [1, 5])["keep"]
    assert not decide([1, 9], [2, 9])["keep"]
    assert not decide([5, 9, 9], [6, 1, 9])["mrr_change"]["diff"] < 0 and decide([5, 5], [1, 6])["keep"] is False
