# Bug localization RAG

Given a GitHub issue, find the files and functions most likely to need the fix. Embedding search picks 20 functions, then an LLM agent, built as a LangGraph workflow, reads their code and explains its choice.

**[Try the live demo](https://bug-locator.fly.dev/)**

**On 159 fresh GitHub issues, scored once, the first function it names was changed by the real fix 86.2% of the time, against 47.2% for a tuned BM25 baseline and 63.5% for embedding search alone.** The issues were opened after the LLM's knowledge cutoff. Details are under [Final test](#final-test-fresh-issues-scored-once).

## Results

### Retrieval on SWE-bench Lite

**On 300 SWE-bench Lite issues, hybrid retrieval puts a file that needed the fix in the top 5 for 95.3% of issues, against 74.7% for a tuned BM25 baseline.** That is a gain of 20.7 points (95% interval: 16.3 to 25.3).

| System | Hit@1 | Hit@5 | Hit@10 | MRR |
| --- | --- | --- | --- | --- |
| BM25 | 51.3% | 74.7% | 81.3% | 0.621 |
| Dense only | **77.0%** | 95.0% | **97.0%** | **0.849** |
| Hybrid | 72.3% | **95.3%** | 96.3% | 0.822 |

The embedding model was trained on data mined from pull requests, so it may have seen SWE-bench's fixes. As a check, the same settings were scored on 58 issues opened and fixed after the model was announced:

| System | Hit@1 | Hit@5 | Hit@10 | MRR |
| --- | --- | --- | --- | --- |
| BM25 | 62.1% | 86.2% | 93.1% | 0.725 |
| Dense only | **93.1%** | **96.6%** | **100.0%** | **0.954** |
| Hybrid | 87.9% | **96.6%** | **100.0%** | 0.927 |

- **The gain over BM25 holds on recent issues.** It is 25.9 points on Hit@1, against 21.0 on test. On Hit@5 it is smaller, at 10.3 points (3.4 to 19.0), where BM25 leaves only 13.8 points to gain.
- **Embeddings do the work, not fusion.** Dense retrieval alone matches hybrid on Hit@5, and hybrid is 4.7 points worse on Hit@1 on test (1.7 to 8.0 worse).

### Final test: fresh issues, scored once

169 issues opened after the LLM's knowledge cutoff and after the embedding model was announced, none of them scored before. The questions, rules and code were [committed first](https://github.com/siddhant-afk/Bug-Localization-RAG/commit/7113efc). Function results cover the 159 issues whose fix changed an existing function.

| System | Function Hit@1 | Function Hit@5 | Function MRR | File Hit@1 | File Hit@5 | Function Hit@1, each repository counted equally |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 | 47.2% | 69.2% | 0.579 | 69.2% | 89.3% | 41.0% |
| Dense | 63.5% | 88.7% | 0.742 | 84.6% | 97.6% | 53.6% |
| Hybrid | 62.3% | 89.3% | 0.736 | 82.2% | 98.2% | 52.3% |
| **Dense + investigator** | **86.2%** | **93.1%** | **0.891** | **95.9%** | **98.8%** | **82.9%** |

- **Main question: does the investigator improve on dense search? Yes.** Function MRR rises by 0.149 (95% interval 0.104 to 0.196).
- **Against BM25,** the full system puts a changed function first 39.0 points more often (30.8 to 47.2).
- **It moved 36 fixes into first place and none out of it.** On dev it was 30 and 9, so expect some harm in general.
- **sympy and Django supply 70% of the function results** (sympy 57; django 54; pytest 15; xarray 10; scikit-learn 9; astropy 7; matplotlib 7). MRR rose in all seven repositories, but five of them have 15 issues or fewer.
- **Many issues give strong hints.** 117 of the 159 contain the name of a changed function. On the other 42, Hit@1 went from 40.5% to 73.8%.
- These are single-file fixes in well-known Python projects, so other code may be harder.

### Functions (dev only)

Ranking individual functions instead of files, on the 209 dev issues whose fix changed an existing function. A hit needs any one changed function.

| System | Hit@1 | Hit@5 | Hit@10 | MRR |
| --- | --- | --- | --- | --- |
| BM25 | 45.5% | 63.2% | 71.3% | 0.542 |
| Dense only | **68.4%** | 84.2% | **88.0%** | **0.759** |
| Hybrid | 65.1% | **85.6%** | 87.6% | 0.741 |

Dense beats BM25 by 21.1 points on Hit@5 (95% interval: 15.3 to 26.8). These are development results, not held-out ones: BM25 and fusion settings were picked on the same issues. Dense's top 10 contains 49% of all changed functions, since many fixes change several.

### Investigator agent

An LLM (`gpt-6-luna`, medium reasoning) reads the issue and the code of dense search's top 20 functions, then picks up to five, each with a reason and a quoted line. Its picks go first and the rest keep their search order. Function-level results:

| Issues and system | Hit@1 | Hit@5 | MRR |
| --- | --- | --- | --- |
| Dev (209), dense search | 68.4% | 84.2% | 0.759 |
| Dev (209), with investigator | **78.5%** | **88.0%** | **0.831** |
| Recent (53), dense search | 73.6% | 94.3% | 0.822 |
| Recent (53), with investigator | **86.8%** | **96.2%** | **0.912** |

- **Kept under a rule set beforehand:** function MRR had to improve reliably on dev. It rose by +0.072 (+0.036 to +0.110).
- **The gain holds on issues the LLM can't have seen.** The recent issues were opened after its knowledge cutoff, and were run once: +0.090 (+0.021 to +0.162). Five of the 58 are left out because their fixes changed no existing function.
- **Reading the code is what helps.** Given only the function names, the LLM did no better than search: +0.004 (-0.030 to +0.038).
- **It isn't always right.** On dev it moved 30 fixes up to first place and 9 out of it. It can't recover the 16 issues where search left every changed function out of the top 20, and it rarely notices when that happens.

### LangGraph workflow

The demo runs the investigator as a [LangGraph](https://github.com/langchain-ai/langgraph) workflow with two steps that a single pass can't do:

```mermaid
graph LR
  search --> investigate --> check[check quotes]
  check -->|quote isn't in the code, once| ask[ask again] --> check
  check -->|no function fits, once| again[search again] --> investigate
  check --> finish
```

- **Same results where it matters:** with the two extra steps off, it gives the published rank on all 262 dev and recent issues checked. The final test above was measured on that single pass, before the extra steps existed.
- **The extra steps were kept under a rule set beforehand:** neither function MRR nor Hit@5 could drop on dev. MRR went from 0.831 to 0.840 and Hit@5 from 88.0% to 89.0%.
- **They rarely run:** 9 of 209 dev issues. Searching again moved two fixes that search had ranked 29th and 32nd to first, and left the other six unchanged. That's too few to call a reliable gain (MRR interval 0.000 to +0.023).

### Tried and dropped: rewriting the issue with an LLM

An LLM (`gpt-6-luna`) rewrote each issue into search queries, which were blended with the original text. The rule, set beforehand, was to keep it only if function MRR reliably improved on dev. It didn't:

| Version | Hit@1 | Hit@5 | MRR | MRR change (95% interval) |
| --- | --- | --- | --- | --- |
| Dense, no rewriting | 68.4% | 84.2% | 0.759 | |
| Symptom + queries | 67.5% | 87.1% | 0.765 | +0.006 (-0.016 to +0.028) |
| Code sketch | 68.9% | 85.6% | 0.757 | -0.001 (-0.034 to +0.031) |
| Both | 67.9% | 85.6% | 0.766 | +0.007 (-0.014 to +0.029) |

It helped a little when issues didn't name the function, and hurt when they did. Asked to name the fix from memory, with no search, the LLM got a changed function right for 42% of issues, so LLM gains on these older issues need checking on newer ones. Details are in [rewrite-v1.json](results/dev/rewrite-v1.json).

### Tried and dropped: verifying the investigator's picks

A second LLM call tried to disprove each of the investigator's picks, using the issue, the picked function, and the functions that call it or that it calls. To be kept, it had to catch at least 40% of the wrong first picks on dev while doubting at most 10% of the right ones. Neither of the two allowed prompt versions did both:

| Version | Wrong picks caught | Right picks doubted | Right when supported |
| --- | --- | --- | --- |
| Required | at least 40% | at most 10% | |
| 1, pick only | 7 of 40 (17.5%) | 10 of 161 (6.2%) | 82.1% |
| 1, with related code | 9 of 40 (22.5%) | 8 of 161 (5.0%) | 83.2% |
| 2, stricter, with related code | 21 of 40 (52.5%) | 41 of 161 (25.5%) | 86.3% |

Without a verifier, 80.1% of first picks are right. Many wrong picks are hard to tell apart: in a sample read by hand, several looked like a reasonable place for a different fix. The code stays in `verify.py`, and the demo keeps saying that reasons aren't checked. Details are in [verify-v1.json](results/dev/verify-v1.json) and [verify-v2.json](results/dev/verify-v2.json).

### Limits

- The recent set is small, so it can't rule out some effect from training exposure.
- Recent issues look easier: 62% name the file or module to fix, against 30% on test. Compare gains over BM25 across the two sets, not raw scores.
- Four of the 12 repositories (seaborn, Flask, Requests and Sphinx) had no eligible recent issues.
- GitHub search doesn't show whether an issue was edited after its fix.
- Results aren't comparable with published numbers, because candidate files and setups differ.

## Demo

![The demo's investigator picking the scikit-learn function that was really fixed, which search had ranked second, with the faulty line highlighted](assets/demo.jpg)

Paste an issue about Django, scikit-learn or pytest to see the ten most likely files, their best-matching functions, and links to the exact lines on GitHub. Then click **Investigate** to have the investigator agent read the top 20 functions and explain its picks. To run it on your machine:

```bash
uv run bugloc demo-index      # needs the embeddings from `bugloc embed recent`; sends nothing
uv run bugloc demo            # then open http://localhost:8000
```

- **Ranking** is the evaluated dense search, with BM25 one click away. A test checks that the demo's top 10 matches the final evaluation.
- **Example issues** come from the recent set and include one miss, one where BM25 does better and one the investigator gets wrong. Each repository is pinned to a commit from before those fixes.
- **Functions** are listed under each file, best match first. On dev, the first one under the top file was changed by the fix 68% of the time.
- **Investigate** runs the LangGraph workflow and shows each step as it happens. It uses the evaluated prompt and settings, and a test checks that the LLM gets the same input. The line it quotes is highlighted, or marked as not found if it isn't in the code. Its reasons aren't checked. It needs an OpenAI key; on the nine examples it took about 2.5 seconds (median) and cost about $0.0013 each.
- **Pasted issues** are sent to Voyage to be embedded, and to OpenAI only if you click Investigate. If Voyage can't be reached, only BM25 results are shown.

### Public site

The same demo runs at [bug-locator.fly.dev](https://bug-locator.fly.dev/), hosted on Fly.io, with limits that keep it cheap to leave open:

- **Spending:** $0.10 a day and $1 a month of OpenAI credit for the whole site, checked before each call. The example issues use stored answers, so they cost nothing.
- **Per visitor:** 5 new investigations and 30 new searches an hour. Past the search limit, keyword results still work.
- **Privacy:** pasted issue text isn't logged or saved by the site. The LLM's answers are stored so that repeats are free, and they can describe the issue.
- **One investigation runs at a time.** Others see that they're waiting, for up to 45 seconds.

```bash
uv run bugloc demo-seed       # store the example answers; needs both keys
fly deploy --ha=false         # after `fly apps create` and `fly secrets import`; set your app name in fly.toml
```

The index isn't in the repository, so deploys are run by hand from a machine that has it. GitHub Actions runs the tests on every push.

## Running the evaluation

```bash
uv sync
cp .env.example .env          # then add your Voyage key to .env
uv run pytest
uv run bugloc tune bm25       # no key needed
uv run bugloc tokens dev      # count tokens; sends nothing
uv run bugloc embed dev
uv run bugloc tune dense
uv run bugloc tune hybrid
uv run bugloc functions      # function-level accuracy on dev
uv run bugloc rewrite        # the dropped LLM experiment; needs OPENAI_API_KEY
uv run bugloc investigate    # the investigator agent; needs OPENAI_API_KEY
uv run bugloc graph          # the LangGraph workflow against published results; needs OPENAI_API_KEY
uv run bugloc verify         # the dropped verify agent; needs OPENAI_API_KEY
uv run bugloc freeze          # writes configs/frozen.yaml; commit it
uv run bugloc collect-recent  # already built: benchmarks/recent.json
uv run bugloc embed test
uv run bugloc embed recent
uv run bugloc evaluate-final  # works once
uv run bugloc collect-fresh   # already built: benchmarks/fresh.json
uv run bugloc embed fresh
uv run bugloc evaluate-fresh  # the final test; works once
```

## Rules of the evaluation

- **Tuning** uses only the full SWE-bench dev split: 225 issues, 223 with an existing Python file in the fix. It shares no repositories with the test set. Settings are picked by MRR.
- **Test** is the 300 SWE-bench Lite issues.
- **Recent** is a set of issues from the same 12 repositories, opened and fixed after `voyage-code-4` was announced on 2026-08-13. The model was trained on data mined from pull requests, so it may have seen SWE-bench's fixes, but it can't have seen these. Selection rules are at the top of [collect.py](src/bugloc/collect.py).
- **Test and recent are scored together, once,** with committed settings. `evaluate-final` refuses to run otherwise, and gold files are not loaded before then. Failed issues count as misses.
- **Fresh** is the final test: the 169 issues that passed the same selection rules as the recent set but weren't drawn for it. The finished system, including the investigator, is scored on it once. The questions and rules were committed before the run, at the top of [fresh.py](src/bugloc/fresh.py). Each issue was read beside its fix first, and none was removed.
- **Headline metric:** Hit@5, hybrid minus BM25, with a paired bootstrap 95% interval.
- **Gold files** are existing Python files changed by the merged fix. A hit needs any one of them.
- **Candidates** are Python files, minus tests (`tests/` folders, `test_*.py`, `*_test.py`, `conftest.py`), for every system. A gold file lost this way counts as a miss.
- **Queries** are the issue text only. `hints_text` is never used, because later comments can reveal the fix.
- **Ties** rank the gold file last.

## How it works

Source is split into function, method, class and module chunks with tree-sitter. Long chunks are split at 3,500 characters (roughly 1,024 tokens).
BM25 is a small NumPy implementation of the Lucene formula, tested against `bm25s`.
Embeddings are Voyage `voyage-code-4` (1,024 dimensions), cached by content hash so each unique chunk is embedded once, and searched exactly.
Hybrid combines the two file rankings with weighted reciprocal rank fusion.

## Which commit was scored

The files in `results/test` and `results/recent` record commit `f821fcf`. The history was later rewritten to remove private notes and an email address, so that commit is now `b167542`. The code, settings and data are identical.
