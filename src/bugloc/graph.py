"""The investigator as a LangGraph workflow.

    search -> investigate -> check_quotes -> finish

    check_quotes -> ask_again -> check_quotes      once, if a quoted line isn't in the code
    check_quotes -> search_again -> investigate    once, if the LLM says none of the functions fit

With extra_steps=False it is the single pass that the final test measured.
"""
import json
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict

os.environ.setdefault("LANGSMITH_TRACING", "false")  # never send issues to LangSmith unless asked to

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from .data import RECENT, ROOT
from .functions import dev_function_gold
from .investigate import (CANDIDATES, INSTRUCTIONS, MAX_PICKS, _rank_repo, _schema, first_gold, function_gold, investigate,
                          prompt_input, quote_is_real, read_answer, with_candidates)
from .llm import CONCURRENCY, MODEL, LLM
from .metrics import paired_bootstrap, summarize

EFFORT = "medium"
Function = tuple[str, str]  # path, qualified name
# Text to search for, and functions to leave out -> the rest in search order, and the code of the first CANDIDATES.
Search = Callable[[str, frozenset[Function]], tuple[list[Function], list[str]]]


class State(TypedDict, total=False):
    repo: str
    text: str
    all_functions: list[Function]  # in the order of the first search
    order: list[Function]  # what the LLM is choosing from now
    code: list[str]
    answer: dict
    wrong_quotes: list[dict]
    asked_again: bool
    earlier: dict | None  # the answer that led to a second search
    picks: list[dict]
    missing: str


def _say(step: str, detail: str = ""):
    get_stream_writer()({"step": step, "detail": detail})


def _satisfied(answer: dict) -> bool:
    return bool(answer["picks"]) and not answer["missing"].strip()


def merge(state: State) -> dict:
    """Final picks. After a second search the newer ones lead, unless that search found nothing either."""
    answers = [state["answer"]]
    if earlier := state.get("earlier"):
        answers = [state["answer"], earlier] if _satisfied(state["answer"]) else [earlier, state["answer"]]
    place = {f: n for n, f in enumerate(state["all_functions"], 1)}
    picks = {}
    for pick in (p for a in answers for p in a["picks"]):
        function = (pick["path"], pick["function"])
        picks.setdefault(function, {**pick, "search_rank": place[function]})
    return {"picks": list(picks.values())[:MAX_PICKS], "missing": "" if _satisfied(state["answer"]) else state["answer"]["missing"].strip()}


def build(search: Search, llm: LLM, extra_steps: bool = True):
    def first_search(state: State) -> dict:
        _say("search")
        order, code = search(state["text"], frozenset())
        return {"all_functions": order, "order": order, "code": code, "asked_again": False, "earlier": None}

    def read(state: State) -> dict:
        _say("investigate")
        return {"answer": investigate(llm, [state], EFFORT)[0]}

    def check_quotes(state: State) -> dict:
        _say("check_quotes")
        return {"wrong_quotes": [p for p in state["answer"]["picks"] if not quote_is_real(p["quote"], state["code"][p["candidate"] - 1])]}

    def ask_again(state: State) -> dict:
        _say("ask_again")
        wrong = "\n".join(f"- candidate {p['candidate']}: {p['quote']}" for p in state["wrong_quotes"])
        text = (f"{prompt_input(state)}\n\n<note>\nYou answered this before, but these quotes are not in the code of the candidate "
                f"they were given for:\n{wrong}\nAnswer again. Copy each quote exactly, as one line of that candidate's code.\n</note>")
        return {"answer": read_answer(state, llm.ask(INSTRUCTIONS, text, "investigation", _schema(True), EFFORT)), "asked_again": True}

    def search_again(state: State) -> dict:
        wanted = state["answer"]["missing"].strip()
        _say("search_again", wanted)
        order, code = search(wanted, frozenset(state["order"][:CANDIDATES]))
        return {"order": order, "code": code, "earlier": state["answer"]}

    def after_check(state: State) -> str:
        if extra_steps and state["wrong_quotes"] and not state["asked_again"]:
            return "ask_again"
        if extra_steps and state["answer"]["missing"].strip() and not state["earlier"]:
            return "search_again"
        return "finish"

    graph = StateGraph(State)
    for name, node in (("search", first_search), ("investigate", read), ("check_quotes", check_quotes), ("ask_again", ask_again),
                       ("search_again", search_again), ("finish", merge)):
        graph.add_node(name, node)
    graph.add_edge(START, "search")
    graph.add_edge("search", "investigate")
    graph.add_edge("investigate", "check_quotes")
    graph.add_conditional_edges("check_quotes", after_check, ["ask_again", "search_again", "finish"])
    graph.add_edge("ask_again", "check_quotes")
    graph.add_edge("search_again", "investigate")
    graph.add_edge("finish", END)
    return graph.compile()


def final_order(result: State) -> list[Function]:
    picked = [(p["path"], p["function"]) for p in result["picks"]]
    return picked + [f for f in result["all_functions"] if f not in set(picked)]


# --- dev check ---

def _stored_search(issue: dict) -> Search:
    """Reuses the ranking already made for the issue text, and searches its snapshot for anything else."""
    def search(text, leave_out):
        if text == issue["text"]:
            return issue["order"], issue["code"]
        from .embed import embed_query
        embed_query(text)  # stores the vector that the ranking below looks up
        [found] = _rank_repo(issue["repo"], [{**issue, "text": text}], leave_out)
        return found["order"], found["code"]
    return search


def _run(llm: LLM, issues: list[dict], extra_steps: bool) -> tuple[list[dict], list[list[str]]]:
    def one(issue):
        steps, result = [], None
        for kind, value in build(_stored_search(issue), llm, extra_steps).stream(
                {"repo": issue["repo"], "text": issue["text"]}, stream_mode=["custom", "values"]):
            if kind == "custom":
                steps.append(value["step"])
            else:
                result = value
        return result, steps
    with ThreadPoolExecutor(CONCURRENCY) as pool:
        results = list(pool.map(one, issues))
    return [r for r, _ in results], [s for _, s in results]


def decide(single: list, extra: list) -> dict:
    """Keep the extra steps only if neither function MRR nor Hit@5 drops. Set before any result was seen."""
    a, b = summarize(single), summarize(extra)
    return {"single_pass": a, "with_extra_steps": b, "mrr_change": paired_bootstrap(extra, single, "mrr"),
            "keep": b["mrr"] >= a["mrr"] and b["hit@5"] >= a["hit@5"]}


def experiment():
    llm = LLM()
    before = llm.spent()
    sets = {"dev": ([i for i in dev_function_gold() if i["functions"]], ROOT / "results" / "dev" / "investigate-v1.json"),
            "recent": ([i for i in function_gold(RECENT) if i["functions"]], ROOT / "results" / "recent" / "investigate.json")}
    ranks = {}
    for name, (issues, path) in sets.items():
        issues = with_candidates(issues)
        saved = {r["instance_id"]: r for r in json.loads(path.read_text())["issues"]}
        results, _ = _run(llm, issues, extra_steps=False)
        ranks[name] = [first_gold(final_order(r), i["functions"]) for r, i in zip(results, issues)]
        same = sum(rank == saved[i["instance_id"]]["ranks"][EFFORT] for rank, i in zip(ranks[name], issues))
        print(f"single pass, {name}: {same} of {len(issues)} ranks match the published ones")
        if same < len(issues):
            raise SystemExit(1)
        sets[name] = issues
    print(f"cost of the comparison: ${llm.spent() - before:.4f}")

    issues = sets["dev"]
    results, steps = _run(llm, issues, extra_steps=True)
    extra = [first_gold(final_order(r), i["functions"]) for r, i in zip(results, issues)]
    decision = decide(ranks["dev"], extra)
    changed = [{"instance_id": i["instance_id"], "steps": s, "rank_before": a, "rank_after": b, "asked_for": (r.get("earlier") or {}).get("missing", ""),
                "picks": [[p["path"], p["function"], p["quote_found"]] for p in r["picks"]]}
               for i, r, s, a, b in zip(issues, results, steps, ranks["dev"], extra) if {"ask_again", "search_again"} & set(s)]
    (ROOT / "results" / "dev" / "graph.json").write_text(json.dumps(
        {"model": MODEL, "effort": EFFORT, **decision, "issues_with_extra_steps": changed}, indent=1) + "\n")
    print(json.dumps(decision, indent=1))
    for c in changed:
        print(c)
    print(f"spent ${llm.spent() - before:.4f}, ${llm.spent():.3f} in all")
