# Bug localization: BM25 vs. hybrid retrieval

Given a GitHub issue, rank the repository's files by how likely they are to need the fix.
This first step compares BM25 with hybrid (BM25 + embeddings) retrieval on SWE-bench Lite.

## Running it

```bash
uv sync
cp .env.example .env          # then add your Voyage key to .env
uv run pytest
uv run bugloc tune bm25       # no key needed
uv run bugloc tokens dev      # count tokens; sends nothing
uv run bugloc embed dev
uv run bugloc tune dense
uv run bugloc tune hybrid
uv run bugloc freeze          # writes configs/frozen.yaml; commit it
uv run bugloc collect-recent  # already built: benchmarks/recent.json
uv run bugloc embed test
uv run bugloc embed recent
uv run bugloc evaluate-final  # works once
```

## Rules of the evaluation

- **Tuning** uses only the full SWE-bench dev split: 225 issues, 223 with an existing Python file in the fix. It shares no repositories with the test set. Settings are picked by MRR.
- **Test** is the 300 SWE-bench Lite issues.
- **Recent** is a set of issues from the same 12 repositories, opened and fixed after `voyage-code-4` was announced on 2026-08-13. The model was trained on data mined from pull requests, so it may have seen SWE-bench's fixes, but it can't have seen these. Selection rules are at the top of [collect.py](src/bugloc/collect.py).
- **Test and recent are scored together, once,** with committed settings. `evaluate-final` refuses to run otherwise, and gold files are not loaded before then. Failed issues count as misses.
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
