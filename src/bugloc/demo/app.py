"""Local web demo: paste an issue, get the files most likely to need the fix."""
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..data import RECENT
from ..embed import embed_query
from .index import INDEX_DIR, REPOS, DemoIndex

MAX_ISSUE_CHARS = 20_000
# Picked to show a range: clear wins, ties, one where BM25 does better (34883) and one miss (15483).
EXAMPLES = [
    "django__django-37438", "django__django-37531", "django__django-37377",
    "scikit-learn__scikit-learn-34816", "scikit-learn__scikit-learn-34883", "scikit-learn__scikit-learn-35440",
    "pytest-dev__pytest-15704", "pytest-dev__pytest-15483", "pytest-dev__pytest-15410",
]
log = logging.getLogger("uvicorn.error")
indexes: dict[str, DemoIndex] = {}
examples: dict[str, dict] = {}


class Search(BaseModel):
    repo: str
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_ISSUE_CHARS)]


@asynccontextmanager
async def lifespan(_: FastAPI):
    indexes.update({repo: DemoIndex.load(repo) for repo in REPOS})
    recent = {r["instance_id"]: r for r in json.loads(RECENT.read_text())}
    examples.update({i: recent[i] for i in EXAMPLES})
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
# Other websites can't reach this server through a hostname they control.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.get("/api/repos")
def repos() -> dict:
    return {"max_chars": MAX_ISSUE_CHARS, "repos": [
        {"repo": x.repo, "commit": x.commit, "date": x.date, "files": len(x.entries),
         "examples": [{"id": i, "text": e["problem_statement"].strip(), "url": e["url"]}
                      for i, e in examples.items() if e["repo"] == x.repo]}
        for x in indexes.values()]}


@app.post("/api/search")
def search(body: Search) -> dict:
    index = indexes.get(body.repo)
    if index is None:
        raise HTTPException(404, "That repository isn't indexed.")
    vector, warning = None, None
    try:
        vector = embed_query(body.text)
    except (Exception, SystemExit) as error:  # keyword search still works without Voyage
        log.warning("Embedding failed: %s", error)
        warning = "Couldn't reach the embedding service, so only keyword results are shown. Details are in the server log."
    return {"repo": index.repo, "commit": index.commit, "warning": warning, **index.search(body.text, vector)}


@app.get("/api/examples/{example_id}/fix")
def fix(example_id: str) -> dict:
    example = examples.get(example_id)
    if example is None:
        raise HTTPException(404, "Unknown example.")
    return {"files": example["gold"], "url": f"https://github.com/{example['repo']}/commit/{example['fix_commit']}"}


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))


def serve(port: int):
    import uvicorn
    if not all((INDEX_DIR / f"{r.replace('/', '__')}.npy").exists() for r in REPOS):
        raise SystemExit("No demo index yet: run `uv run bugloc demo-index` first.")
    uvicorn.run(app, host="127.0.0.1", port=port)
