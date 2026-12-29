import math

from bugloc.chunking import chunk_source
from bugloc.verify import decide, functions_by_name, prompt_input, related_code, verify

SOURCE = """class Box:
    def __init__(self, n):
        self.n = check(n)

    @property
    def size(self):
        return self.n

def check(n):
    return int(n)

def make():
    return Box(1)

def show(box):
    return box.size
"""
FUNCTIONS = functions_by_name(chunk_source("a.py", SOURCE) + chunk_source("b.py", "def far():\n    return check(2)\n"))


def names(found):
    return [name for (_, name), _ in found]


def test_related_code_follows_calls_constructors_and_properties():
    assert names(related_code(("a.py", "check"), FUNCTIONS)["callers"]) == ["Box.__init__", "far"]  # same file first
    init = related_code(("a.py", "Box.__init__"), FUNCTIONS)
    assert names(init["callers"]) == ["make"] and names(init["callees"]) == ["check"]
    assert names(related_code(("a.py", "Box.size"), FUNCTIONS)["callers"]) == ["show"]


def test_common_names_only_match_in_the_same_file():
    functions = {(f"{n}.py", "run"): "def run():\n    pass" for n in range(4)}
    functions |= {("0.py", "near"): "def near():\n    run()", ("9.py", "far"): "def far():\n    run()"}
    assert names(related_code(("0.py", "run"), functions)["callers"]) == ["near"]
    assert names(related_code(("9.py", "far"), functions)["callees"]) == []


def claim():
    return {"repo": "o/r", "text": "breaks", "path": "a.py", "function": "check", "reason": "why", "search_rank": 7, "right": True,
            "code": FUNCTIONS["a.py", "check"], **related_code(("a.py", "check"), FUNCTIONS)}


def test_prompt_hides_the_answer_and_search_rank():
    text = prompt_input(claim())
    assert "return check(2)" in text and "return check(2)" not in prompt_input(claim(), with_related=False)
    assert "7" not in text and "right" not in text.lower()


def test_verify_checks_quotes_only_against_code_it_was_shown():
    class Fake:
        def ask_all(self, instructions, texts, name, schema, effort):
            return [{"trace": "t", "verdict": "doubtful", "reason": "r", "quote": "return check(2)"} for _ in texts]
    assert verify(Fake(), [claim()])[0]["quote_found"]
    assert not verify(Fake(), [claim()], with_related=False)[0]["quote_found"]


def picks(right_ok, right_doubted, wrong_ok, wrong_doubted, top=True):
    return [(True, False, top)] * right_ok + [(True, True, top)] * right_doubted + \
           [(False, False, top)] * wrong_ok + [(False, True, top)] * wrong_doubted


def test_decision_rule():
    assert decide(picks(90, 10, 60, 40))["keep"]  # exactly at both limits
    assert not decide(picks(89, 11, 60, 40))["keep"]
    assert not decide(picks(90, 10, 61, 39))["keep"]
    nothing = decide(picks(80, 0, 20, 0))
    assert not nothing["keep"] and math.isnan(nothing["gap"]["low"])


def test_repeating_the_free_check_is_not_enough():
    # Doubting exactly the picks search didn't rank first adds nothing within either group.
    copycat = [(True, False, True)] * 90 + [(False, False, True)] * 10 + [(True, True, False)] * 5 + [(False, True, False)] * 20
    result = decide(copycat)
    assert result["caught"] > 0.4 and result["false_doubt"] < 0.1 and not result["keep"]
