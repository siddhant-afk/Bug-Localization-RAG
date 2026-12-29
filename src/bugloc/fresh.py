"""The final test: score the finished system once, on issues that nothing has been scored on.

Rules, fixed before any result was seen:
1. The set is every issue that passed the rules in collect.py but was not drawn for the recent set.
   Its pairs were read before scoring; only clear mismatches would have been removed, and there were none.
2. Main question: does the investigator improve function MRR over dense search? Yes only if the paired
   95% interval is above zero.
3. Second question: how far is the full system ahead of BM25 on function Hit@1?
4. Everything else is supporting detail, including averages that count each repository equally.
5. Functions are scored on issues whose fix changed an existing function. Files are scored on all issues; for the
   investigator, files are ordered by their first function in its list, and files without functions come last.
6. An issue whose LLM call fails keeps its search order and is counted. With more than MAX_FAILURES, or at the
   spending cap, the run stops and shows and writes nothing.
7. One run, with committed code. Nothing is changed afterwards.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

from .data import FRESH, RECENT, ROOT, Issue
from .evaluate import key, run as run_files
from .functions import names_a_function, run as run_functions
from .guard import check_test_unlocked
from .investigate import first_gold, function_gold, investigate, reorder, with_candidates
from .llm import CONCURRENCY, MODEL, LLM, SpendingCap
from .metrics import paired_bootstrap, summarize

EFFORT = "medium"
MAX_FAILURES = 5
SEARCH = ("bm25", "dense", "hybrid")
SYSTEMS = (*SEARCH, "investigator")
METRICS = ("hit@1", "hit@5", "hit@10", "mrr")
PAIRS = (("investigator", "dense"), ("investigator", "bm25"), ("dense", "bm25"), ("hybrid", "bm25"))
RESULTS = ROOT / "results"


def file_order(functions: list[tuple[str, str]], files: list[str]) -> list[str]:
    """Files by their first function, then the files that hold no function."""
    return list(dict.fromkeys([path for path, _ in functions] + files))


def ask_each(llm: LLM, issues: list[dict]) -> list[dict | None]:
    """The investigator's answer for each issue, or None where the call failed."""
    def one(issue):
        try:
            return investigate(llm, [issue], EFFORT)[0]
        except SpendingCap:
            raise
        except Exception:
            return None
    with ThreadPoolExecutor(CONCURRENCY) as pool:
        answers = list(pool.map(one, issues))
    if (failed := answers.count(None)) > MAX_FAILURES:
        raise SystemExit(f"{failed} LLM calls failed, so nothing was scored. Rerun to resume from the cache.")
    return answers


def score(path) -> dict:
    """Function and file ranks of every system, per issue. Prints nothing about the results."""
    issues = with_candidates(function_gold(path))
    answers = ask_each(LLM(), issues)
    frozen = yaml.safe_load((ROOT / "configs" / "frozen.yaml").read_text())
    tuned = json.loads((RESULTS / "dev" / "functions.json").read_text())["configs"]

    with_function = [i for i in issues if i["functions"]]
    by_function = run_functions(with_function, [tuned[s] for s in SEARCH])
    by_file = run_files([Issue(i["instance_id"], i["repo"], i["commit"], i["text"], frozenset(i["files"])) for i in issues],
                        [frozen[s] for s in SEARCH], top=10)
    records = []
    for issue, answer in zip(issues, answers):
        name, order = issue["instance_id"], reorder(issue["order"], answer["picks"] if answer else [])
        files = {s: by_file[key(frozen[s])][name] for s in SEARCH}
        record = {"instance_id": name, "repo": issue["repo"], "gold_files": sorted(issue["files"]),
                  "gold_functions": sorted(map(list, issue["functions"])), "names_a_function": names_a_function(issue),
                  "file_ranks": {**{s: files[s]["rank"] for s in SEARCH},
                                 "investigator": first_gold(file_order(order, issue["all_files"]), issue["files"])},
                  "search_errors": sorted(s for s in SEARCH if "error" in files[s]), "llm_failed": answer is None, "answer": answer}
        if issue["functions"]:
            record["function_ranks"] = {**{s: by_function[key(tuned[s])][name]["rank"] for s in SEARCH},
                                        "investigator": first_gold(order, issue["functions"])}
        records.append(record)
    return {"configs": {"files": frozen, "functions": tuned}, "issues": records}


def summarize_level(records: list[dict], level: str) -> dict:
    """Metrics for each system over all issues and by repository, with paired differences."""
    records = [r for r in records if level in r]

    def table(rows):
        return {s: summarize([r[level][s] for r in rows]) for s in SYSTEMS}

    def column(s):
        return [r[level][s] for r in records]

    by_repo = {repo: table([r for r in records if r["repo"] == repo]) for repo in sorted({r["repo"] for r in records})}
    named = [r for r in records if r["names_a_function"]]
    vague = [r for r in records if not r["names_a_function"]]
    return {"all": table(records), "by_repo": by_repo,
            "each_repo_counted_equally": {s: {m: float(np.mean([t[s][m] for t in by_repo.values()])) for m in METRICS} for s in SYSTEMS},
            **({"names_a_changed_function": table(named)} if named else {}), **({"does_not": table(vague)} if vague else {}),
            "differences": {f"{a}_minus_{b}": {m: paired_bootstrap(column(a), column(b), m) for m in METRICS} for a, b in PAIRS}}


def report(records: list[dict]) -> dict:
    functions = summarize_level(records, "function_ranks")
    ranks = [r["function_ranks"] for r in records if "function_ranks" in r]
    quotes = [p["quote_found"] for r in records if r["answer"] for p in r["answer"]["picks"]]
    return {
        "main_question": {"question": "Does the investigator improve function MRR over dense search?",
                          "answer": "yes" if functions["differences"]["investigator_minus_dense"]["mrr"]["low"] > 0 else "no",
                          **functions["differences"]["investigator_minus_dense"]["mrr"]},
        "second_question": {"question": "How far is the investigator ahead of BM25 on function Hit@1?",
                            **functions["differences"]["investigator_minus_bm25"]["hit@1"]},
        "functions": functions, "files": summarize_level(records, "file_ranks"),
        "investigator_moves": {"to_first": sum(r["investigator"] == 1 != r["dense"] for r in ranks),
                               "out_of_first": sum(r["dense"] == 1 != r["investigator"] for r in ranks)},
        "quotes_found_in_code": {"share": float(np.mean(quotes)) if quotes else None, "n": len(quotes)},
        "llm_failures": [r["instance_id"] for r in records if r["llm_failed"]],
        "search_errors": [r["instance_id"] for r in records if r["search_errors"]]}


def _print(summary: dict):
    for level in ("functions", "files"):
        for group in ("all", "each_repo_counted_equally"):
            print(f"\n{level}, {group.replace('_', ' ')} (n={summary[level]['all']['dense']['n']})" + "".join(f"{m:>9}" for m in METRICS))
            for s in SYSTEMS:
                print(f"  {s:<44}" + "".join(f"{summary[level][group][s][m]:>9.3f}" for m in METRICS))
    for name in ("main_question", "second_question", "investigator_moves", "quotes_found_in_code", "llm_failures", "search_errors"):
        print(f"\n{name}: {json.dumps(summary[name])}")


def check():
    """Rescore the recent set and compare with its published ranks. Prints only whether they match."""
    scored = {r["instance_id"]: r for r in score(RECENT)["issues"]}
    files = json.loads((RESULTS / "recent" / "issues.json").read_text())
    functions = json.loads((RESULTS / "recent" / "investigate.json").read_text())["issues"]
    pairs = [(scored[r["instance_id"]]["file_ranks"][s], r["rank"]) for s in SEARCH for r in files[s]]
    pairs += [(scored[r["instance_id"]]["function_ranks"][a], r["ranks"][b]) for r in functions
              for a, b in (("dense", "baseline"), ("investigator", EFFORT))]
    wrong = sum(a != b for a, b in pairs)
    print(f"{len(pairs) - wrong} of {len(pairs)} ranks match the published results")
    if wrong:
        raise SystemExit(1)


def evaluate():
    """Score the fresh set, once."""
    if (RESULTS / "fresh").exists():
        raise SystemExit("results/fresh already exists: the final test runs once.")
    commit = check_test_unlocked(done=("test", "recent"))
    scored = score(FRESH)
    summary = {"commit": commit, "model": MODEL, "effort": EFFORT, "configs": scored["configs"], **report(scored["issues"])}
    (RESULTS / "fresh").mkdir()
    for name, value in (("summary", summary), ("issues", scored["issues"])):
        (RESULTS / "fresh" / f"{name}.json").write_text(json.dumps(value, indent=1) + "\n")
    _print(summary)
