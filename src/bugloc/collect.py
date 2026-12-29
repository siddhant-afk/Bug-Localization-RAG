"""Build the recent-issue set: bugs reported and fixed after the embedding model came out.

Selection rules, fixed before any system was scored on these issues:
1. Same 12 repositories as SWE-bench Lite test.
2. Issue opened, and fix merged to the default branch, on or after CUTOFF.
3. The fix closes exactly one issue, and no other fix in the window closes that issue.
4. The fix changes exactly one existing non-test Python file, adds none, and touches a test file.
   (Docs and changelog files are ignored.)
5. The issue text has at least MIN_WORDS words and does not mention the fixing pull request.
6. At most PER_REPO issues per repository, drawn with a fixed random seed.
7. Picks listed in EXCLUDED are dropped without replacement. Decided before any scoring.
"""
import csv
import io
import json
import random
import re
import subprocess
import time
from collections import Counter

import httpx

from .data import DATA, FRESH, ROOT, load_issues
from .snapshots import ensure_clone, is_test_file

CUTOFF = "2026-08-14"  # voyage-code-4 was announced on 2026-08-13
MIN_WORDS, PER_REPO, SEED = 40, 8, 0
EXCLUDED = {
    "scikit-learn__scikit-learn-35252": "Release-wide deprecation checklist; the linked fix was only its last item.",
}
RAW = DATA / "recent" / "raw.json"
OUT = ROOT / "benchmarks" / "recent.json"
AGENT = {"User-Agent": "bugloc-research"}
DJANGO = "django/django"
_REF = "refs/bugloc/recent"


def fetch_github(repos: list[str]) -> dict[str, list[dict]]:
    """Merged PRs and closed issues since CUTOFF. Resumable; ten requests a minute without a login."""
    RAW.parent.mkdir(parents=True, exist_ok=True)
    raw = json.loads(RAW.read_text()) if RAW.exists() else {}
    fields = ("number", "title", "body", "created_at", "closed_at", "updated_at", "html_url")
    with httpx.Client(headers=AGENT, timeout=60) as client:
        for repo in repos:
            for kind, query in (("prs", "is:pr is:merged merged"), ("issues", "is:issue is:closed created")):
                name, items, page = f"{repo}|{kind}", [], 1
                while name not in raw:
                    r = client.get("https://api.github.com/search/issues",
                                   params={"q": f"repo:{repo} {query}:>={CUTOFF}", "per_page": 100, "page": page})
                    if r.status_code in (403, 429):
                        time.sleep(15)
                        continue
                    r.raise_for_status()
                    items += [{f: i.get(f) for f in fields} for i in r.json()["items"]]
                    time.sleep(6.2)
                    if page * 100 >= min(r.json()["total_count"], 1000):
                        raw[name] = items
                        RAW.write_text(json.dumps(raw))
                    page += 1
    return raw


def closed_issues(repo: str, text: str) -> set[int]:
    """Issue numbers that a pull request description says it closes."""
    text = re.sub(r"<!--.*?-->", "", text or "", flags=re.S)
    target = rf"(?:{re.escape(repo)})?#(\d+)|https://github\.com/{re.escape(repo)}/issues/(\d+)"
    found = re.findall(rf"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\b:?\s+(?:{target})", text, re.I)
    return {int(a or b) for a, b in found}


def single_source_file(changes: list[tuple[str, str]]) -> str | None:
    """The one existing non-test Python file a fix changed, if rule 4 holds."""
    python = [(s, p) for s, p in changes if p.endswith(".py")]
    source = [(s, p) for s, p in python if not _is_test_path(p)]
    if len(source) == 1 and source[0][0] in "MD" and len(python) > 1:
        return source[0][1]
    return None


def _is_test_path(path: str) -> bool:
    # Wider than the retrieval filter: pytest and sympy also keep tests under testing/ and test/.
    return is_test_file(path) or path.startswith(("testing/", "test/"))


def _git(repo: str, *args) -> str:
    return subprocess.run(["git", "-C", str(ensure_clone(repo)), *args], check=True, capture_output=True, text=True).stdout


def _merges(repo: str, fetch: bool) -> list[tuple[str, str, str]]:
    """(commit, first parent, subject) for each change landed on the default branch since CUTOFF."""
    if fetch:
        _git(repo, "fetch", "--quiet", "origin", f"HEAD:{_REF}")
    log = _git(repo, "log", "--first-parent", f"--since={CUTOFF}T00:00:00Z", "--format=%H%x09%P%x09%s", _REF)
    rows = [line.split("\t", 2) for line in log.splitlines()]
    return [(commit, parents.split()[0], subject) for commit, parents, subject in rows]


def _changes(repo: str, base: str, commit: str) -> list[tuple[str, str]]:
    out = _git(repo, "diff", "--name-status", "--no-renames", base, commit)
    return [tuple(line.split("\t", 1)) for line in out.splitlines()]


def _pr_number(subject: str) -> int | None:
    m = re.match(r"Merge pull request #(\d+) ", subject) or re.search(r"\(#(\d+)\)$", subject)
    return int(m[1]) if m else None


def _github_candidates(repo: str, raw: dict, fetch: bool) -> list[dict]:
    issues = {i["number"]: i for i in raw[f"{repo}|issues"]}
    prs = {p["number"]: p for p in raw[f"{repo}|prs"]}
    fixes = {n: closed_issues(repo, f"{p['title']}\n{p['body']}") for n, p in prs.items()}
    times_closed = Counter(i for closed in fixes.values() for i in closed)
    found = []
    for commit, base, subject in _merges(repo, fetch):
        pr = _pr_number(subject)
        closed = fixes.get(pr, set())
        if len(closed) != 1 or times_closed[number := next(iter(closed))] != 1 or number not in issues:
            continue
        gold = single_source_file(_changes(repo, base, commit))
        issue = issues[number]
        text = f"{issue['title']}\n{issue['body'] or ''}"
        if gold and not re.search(rf"(?:#|/pull/){pr}\b", text):
            found.append(_record(repo, number, issue["html_url"], issue["created_at"], text, base, commit, gold))
    return found


def _django_candidates(fetch: bool) -> list[dict]:
    """Django tracks bugs in Trac; its commits start with `Fixed #<ticket>`."""
    merges = [(c, b, [int(n) for n in re.findall(r"#(\d+)", m[1])])
              for c, b, s in _merges(DJANGO, fetch) if (m := re.match(r"Fixed (#\d+(?:, #\d+)*)", s))]
    times_closed = Counter(n for _, _, tickets in merges for n in tickets)
    found = []
    with httpx.Client(headers=AGENT, timeout=60, follow_redirects=True) as client:
        for commit, base, tickets in merges:
            if len(tickets) != 1 or times_closed[tickets[0]] != 1:
                continue
            gold = single_source_file(_changes(DJANGO, base, commit))
            if not gold:
                continue
            url = f"https://code.djangoproject.com/ticket/{tickets[0]}"
            cache = DATA / "recent" / f"trac-{tickets[0]}.json"
            if not cache.exists():
                page = client.get(url).raise_for_status().text
                body = client.get(url, params={"format": "csv"}).raise_for_status().content.decode("utf-8-sig")
                row = next(csv.DictReader(io.StringIO(body)))
                cache.write_text(json.dumps({"html": page, "summary": row["summary"], "description": row["description"]}))
                time.sleep(1)
            ticket = json.loads(cache.read_text())
            opened = _trac_opened(ticket["html"])
            if opened >= CUTOFF:
                text = f"{ticket['summary']}\n{ticket['description']}"
                found.append(_record(DJANGO, tickets[0], url, opened, text, base, commit, gold))
    return found


def _trac_opened(page: str) -> str:
    """Date the ticket was opened, as YYYY-MM-DD."""
    m = re.search(r'Opened\s*<a[^>]*title="[^"]*?(\w{3} \d{1,2}, \d{4})', page)
    if not m:
        raise ValueError("Could not find the opened date on a Trac ticket page")
    return time.strftime("%Y-%m-%d", time.strptime(m[1], "%b %d, %Y"))


def _record(repo, number, url, opened, text, base, commit, gold) -> dict:
    return {"instance_id": f"{repo.replace('/', '__')}-{number}", "repo": repo, "url": url, "opened": opened[:10],
            "base_commit": base, "fix_commit": commit, "problem_statement": text, "gold": [gold]}


def _eligible(repo: str, raw: dict, fetch: bool) -> list[dict]:
    found = _django_candidates(fetch) if repo == DJANGO else _github_candidates(repo, raw, fetch)
    return sorted((c for c in found if len(c["problem_statement"].split()) >= MIN_WORDS), key=lambda c: c["instance_id"])


def build():
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists; it is built once.")
    repos = sorted({i.repo for i in load_issues("test")})
    raw = fetch_github([r for r in repos if r != DJANGO])
    chosen, rng = [], random.Random(SEED)
    for repo in repos:
        found = _eligible(repo, raw, fetch=True)
        picked = rng.sample(found, min(PER_REPO, len(found)))
        print(f"{repo:<28}{len(found):>4} eligible{len(picked):>4} picked")
        chosen += sorted((c for c in picked if c["instance_id"] not in EXCLUDED), key=lambda c: c["instance_id"])
    _save(OUT, chosen)


def build_fresh():
    """Every eligible issue that wasn't drawn for the recent set, from what was already downloaded."""
    if FRESH.exists():
        raise SystemExit(f"{FRESH} already exists; it is built once.")
    drawn = {r["instance_id"] for r in json.loads(OUT.read_text())} | set(EXCLUDED)
    raw, chosen = json.loads(RAW.read_text()), []
    for repo in sorted({i.repo for i in load_issues("test")}):
        left = [c for c in _eligible(repo, raw, fetch=False) if c["instance_id"] not in drawn]
        print(f"{repo:<28}{len(left):>4} not scored yet")
        chosen += left
    _save(FRESH, chosen)


def _save(path, chosen: list[dict]):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(chosen, indent=1) + "\n")
    print(f"{len(chosen)} issues written to {path.relative_to(ROOT)}")
