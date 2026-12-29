import json

import pytest

from bugloc import fresh
from bugloc.data import FRESH, RECENT, load_issues
from bugloc.guard import TestSetLocked, check_test_unlocked
from bugloc.llm import SpendingCap
from test_guard import git


def record(name, repo, dense, investigator, bm25=5, functions=True, answer=None):
    ranks = {"bm25": bm25, "dense": dense, "hybrid": dense, "investigator": investigator}
    out = {"instance_id": name, "repo": repo, "names_a_function": True, "file_ranks": ranks, "search_errors": [],
           "llm_failed": answer is None, "answer": answer}
    return {**out, "function_ranks": ranks} if functions else out


def test_fresh_and_recent_share_no_issue_and_gold_stays_hidden():
    recent, new = (json.loads(p.read_text()) for p in (RECENT, FRESH))
    assert len(new) == 169 and not {r["instance_id"] for r in recent} & {r["instance_id"] for r in new}
    assert all(i.gold is None for i in load_issues("fresh"))


def test_file_order_follows_functions_then_the_rest():
    assert fresh.file_order([("b", "f"), ("a", "g"), ("b", "h")], ["a", "b", "c"]) == ["b", "a", "c"]


def test_report_answers_the_main_question_by_its_interval():
    better = fresh.report([record(str(n), "r", 2, 1) for n in range(40)])
    assert better["main_question"]["answer"] == "yes" and better["investigator_moves"] == {"to_first": 40, "out_of_first": 0}
    assert better["second_question"]["diff"] == 1.0
    assert fresh.report([record(str(n), "r", 2, 2) for n in range(40)])["main_question"]["answer"] == "no"


def test_repositories_can_be_counted_equally_and_files_use_every_issue():
    rows = [record(str(n), "big", 1, 1) for n in range(9)] + [record("x", "small", None, None), record("y", "small", None, None, functions=False)]
    out = fresh.report(rows)
    assert out["functions"]["all"]["dense"]["hit@1"] == 0.9 and out["functions"]["all"]["dense"]["n"] == 10
    assert out["functions"]["each_repo_counted_equally"]["dense"]["hit@1"] == 0.5
    assert out["files"]["all"]["dense"]["n"] == 11


def test_failed_calls_are_kept_but_too_many_or_the_cap_stop_the_run(monkeypatch):
    def fake(bad, error):
        def one(llm, issues, effort):
            if issues[0] in bad:
                raise error
            return [{"picks": []}]
        return one
    monkeypatch.setattr(fresh, "investigate", fake({1, 2}, RuntimeError("x")))
    assert fresh.ask_each(None, [1, 2, 3]) == [None, None, {"picks": []}]
    monkeypatch.setattr(fresh, "investigate", fake(set(range(6)), RuntimeError("x")))
    with pytest.raises(SystemExit):
        fresh.ask_each(None, list(range(20)))
    monkeypatch.setattr(fresh, "investigate", fake({1}, SpendingCap("x")))
    with pytest.raises(SpendingCap):
        fresh.ask_each(None, [1, 2])


def test_guard_accepts_finished_splits_but_not_uncommitted_code(tmp_path):
    git(tmp_path, "init")
    for folder in ("configs", "results/test", "results/recent"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "frozen.yaml").write_text("a: 1\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "x")
    done = ("test", "recent")
    assert check_test_unlocked(tmp_path, done)
    with pytest.raises(TestSetLocked, match="once"):
        check_test_unlocked(tmp_path)
    (tmp_path / "code.py").write_text("x")
    with pytest.raises(TestSetLocked, match="Uncommitted"):
        check_test_unlocked(tmp_path, done)
