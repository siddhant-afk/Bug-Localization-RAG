import argparse
import itertools
import json
from collections import defaultdict

import yaml

from .data import HELD_OUT, ROOT, lite_dev_ids, load_issues
from .evaluate import key, run
from .guard import check_test_unlocked
from .metrics import paired_bootstrap, summarize

RESULTS, CONFIGS = ROOT / "results", ROOT / "configs"
SYSTEMS = ("bm25", "dense", "hybrid")
METRICS = ("hit@1", "hit@5", "hit@10", "mrr")


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n")


def _expand(options: dict) -> list[dict]:
    return [dict(zip(options, values)) for values in itertools.product(*options.values())]


def grid(system: str, chosen: dict) -> list[dict]:
    options = yaml.safe_load((CONFIGS / "dev_grid.yaml").read_text())[system]
    configs = [{"system": system, **c} for c in _expand(options)]
    if system == "bm25":
        for c in configs:
            if c["unit"] == "file":
                c["agg"] = "none"
        configs = list({key(c): c for c in configs}.values())
    if system == "hybrid":
        configs = [{**c, "bm25": chosen["bm25"], "dense": chosen["dense"]} for c in configs]
    return configs


def _row(label, s):
    print(f"{label:<28}{s['n']:>5}" + "".join(f"{s[m]:>9.3f}" for m in METRICS))


def tune(system: str):
    """Pick settings by MRR on the dev split, and check them leaving out each repo."""
    issues = [i for i in load_issues("dev") if i.gold]
    chosen_path = RESULTS / "dev" / "chosen.json"
    chosen = json.loads(chosen_path.read_text()) if chosen_path.exists() else {}
    configs = grid(system, chosen)
    results = run(issues, configs, top=10)
    ranks = {k: {i: r["rank"] for i, r in v.items()} for k, v in results.items()}
    errors = {i: r["error"] for v in results.values() for i, r in v.items() if "error" in r}
    if errors:
        raise SystemExit(f"{len(errors)} dev issues failed, first:\n{next(iter(errors.values()))}")

    def score(k, ids):
        return summarize([ranks[k][i] for i in ids])

    everyone = [i.instance_id for i in issues]
    order = sorted(ranks, key=lambda k: -score(k, everyone)["mrr"])
    best = order[0]

    repos = defaultdict(list)
    for i in issues:
        repos[i.repo].append(i.instance_id)
    held_out, picks = [], {}
    for repo, ids in repos.items():
        rest = [i for i in everyone if i not in set(ids)]
        pick = max(ranks, key=lambda k: score(k, rest)["mrr"])
        picks[repo] = json.loads(pick)
        held_out += [ranks[pick][i] for i in ids]

    lite = lite_dev_ids()
    subsets = {"dev": everyone,
               "dev, leave-one-repo-out": None,
               "dev, single-file fixes": [i.instance_id for i in issues if len(i.gold) == 1],
               "Lite dev": [i for i in everyone if i in lite]}
    subsets.update({f"  {r}": ids for r, ids in repos.items()})
    summary = {name: summarize(held_out) if ids is None else score(best, ids) for name, ids in subsets.items()}

    print(f"{len(configs)} {system} configs. Best by MRR: {best}\n")
    print(f"{'':<28}{'n':>5}" + "".join(f"{m:>9}" for m in METRICS))
    for name, s in summary.items():
        _row(name, s)
    print("\nTop 5 configs (all are in the results file):")
    for k in order[:5]:
        _row("", score(k, everyone))
        print("   ", k)

    chosen[system] = json.loads(best)
    # Later stages depend on earlier choices.
    if system != "hybrid":
        chosen.pop("hybrid", None)
    _write(chosen_path, chosen)
    _write(RESULTS / "dev" / f"{system}.json",
           {"best": json.loads(best), "summary": summary, "leave_one_repo_out_picks": picks,
            "grid": [{"config": json.loads(k), **score(k, everyone)} for k in order],
            "issues": [{k: v for k, v in results[best][i].items() if k != "config"} for i in everyone]})


def freeze():
    chosen = json.loads((RESULTS / "dev" / "chosen.json").read_text())
    missing = {"bm25", "dense", "hybrid"} - set(chosen)
    if missing:
        raise SystemExit(f"Not tuned yet: {sorted(missing)}")
    (CONFIGS / "frozen.yaml").write_text("# Chosen on dev. Commit before evaluating test.\n" + yaml.safe_dump(chosen))


def _score(split: str, frozen: dict) -> tuple[dict, dict]:
    issues = load_issues(split, unlock_gold=True)
    results = run(issues, [frozen[s] for s in SYSTEMS], top=10)
    records = {s: [results[key(frozen[s])][i.instance_id] for i in issues] for s in SYSTEMS}
    ranks = {s: [r["rank"] for r in v] for s, v in records.items()}
    pairs = (("hybrid", "bm25"), ("dense", "bm25"), ("hybrid", "dense"))
    report = {
        "summary": {s: summarize(r) for s, r in ranks.items()},
        "differences": {f"{a}_minus_{b}": {m: paired_bootstrap(ranks[a], ranks[b], m) for m in METRICS} for a, b in pairs},
        "errors": sorted({r["instance_id"] for v in records.values() for r in v if "error" in r}),
        "by_repo": {repo: {s: summarize([r for r, i in zip(ranks[s], issues) if i.repo == repo]) for s in SYSTEMS}
                    for repo in sorted({i.repo for i in issues})},
    }
    return report, {s: [{k: x for k, x in r.items() if k != "config"} for r in v] for s, v in records.items()}


def evaluate_final():
    """Score test and recent together, once, with the committed settings."""
    commit = check_test_unlocked()
    frozen = yaml.safe_load((CONFIGS / "frozen.yaml").read_text())
    scored = {split: _score(split, frozen) for split in HELD_OUT}  # write nothing until both are done
    for split, (report, records) in scored.items():
        _write(RESULTS / split / "summary.json", {"commit": commit, "configs": frozen, **report})
        _write(RESULTS / split / "issues.json", records)
        print(f"\n{split:<28}{'n':>5}" + "".join(f"{m:>9}" for m in METRICS))
        for system in SYSTEMS:
            _row(system, report["summary"][system])
        for pair, d in report["differences"].items():
            print(f"{pair:<28} Hit@5 {d['hit@5']['diff']:+.3f} [{d['hit@5']['low']:+.3f}, {d['hit@5']['high']:+.3f}]")
        print("errors:", report["errors"])


def main():
    parser = argparse.ArgumentParser(prog="bugloc")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("tune", help="search settings on dev").add_argument("system", choices=SYSTEMS)
    for name, text in (("tokens", "count tokens left to embed; sends nothing"), ("embed", "embed what is missing")):
        sub.add_parser(name, help=text).add_argument("split", choices=["dev", *HELD_OUT])
    sub.add_parser("freeze", help="write configs/frozen.yaml from the dev choices")
    sub.add_parser("evaluate-final", help="score the test and recent issues, once")
    sub.add_parser("collect-recent", help="build benchmarks/recent.json")
    sub.add_parser("demo-index", help="build the demo's index from stored embeddings; sends nothing")
    sub.add_parser("demo", help="serve the demo on this machine").add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "tune":
        tune(args.system)
    elif args.command in ("tokens", "embed"):
        from . import embed
        embed.prepare(args.split, send=args.command == "embed")
    elif args.command == "freeze":
        freeze()
    elif args.command == "collect-recent":
        from .collect import build
        build()
    elif args.command == "demo-index":
        from .demo.index import build
        build()
    elif args.command == "demo":
        from .demo.app import serve
        serve(args.port)
    else:
        evaluate_final()
