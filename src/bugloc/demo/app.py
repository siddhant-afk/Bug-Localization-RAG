"""Local web demo: paste an issue, get the files most likely to need the fix."""
import json
import logging
import queue
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..data import RECENT
from ..embed import embed_query
from ..llm import LLM, SpendingCap
from . import public
from .index import EXAMPLES, INDEX_DIR, REPOS, DemoIndex, example_functions

MAX_ISSUE_CHARS = 20_000
log = logging.getLogger("uvicorn.error")
indexes: dict[str, DemoIndex] = {}
examples: dict[str, dict] = {}
new_searches = public.HourlyLimit(public.SEARCHES_PER_HOUR)
new_investigations = public.HourlyLimit(public.INVESTIGATIONS_PER_HOUR)
MAX_WAIT = 45  # seconds in the queue; the host drops connections that stay silent for 60
investigating = threading.Lock()  # one at a time, so a repeated request finds the cached answer


class Search(BaseModel):
    repo: str
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_ISSUE_CHARS)]


@asynccontextmanager
async def lifespan(_: FastAPI):
    indexes.update({repo: DemoIndex.load(repo) for repo in REPOS})
    recent = {r["instance_id"]: r for r in json.loads(RECENT.read_text())}
    functions = example_functions()
    examples.update({i: {**recent[i], "functions": functions[i]} for i in EXAMPLES})
    if public.PUBLIC:
        public.load_seed()
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
# Other websites can't reach this server through a hostname they control.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=public.HOSTS or ["localhost", "127.0.0.1", "testserver"])


@app.middleware("http")
async def security_headers(request, call_next):
    size = request.headers.get("content-length", "")
    if request.method == "POST" and not (size.isdigit() and int(size) <= public.MAX_BODY):
        response = JSONResponse({"detail": "That request is too large."}, 413)
    else:
        response = await call_next(request)
    response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.get("/api/repos")
def repos() -> dict:
    return {"max_chars": MAX_ISSUE_CHARS, "public": public.PUBLIC, "repos": [
        {"repo": x.repo, "commit": x.commit, "date": x.date, "files": len(x.entries),
         "examples": [{"id": i, "text": e["problem_statement"].strip(), "url": e["url"]}
                      for i, e in examples.items() if e["repo"] == x.repo]}
        for x in indexes.values()]}


@app.post("/api/search")
def search(body: Search, request: Request) -> dict:
    index = indexes.get(body.repo)
    if index is None:
        raise HTTPException(404, "That repository isn't indexed.")
    vector, warning = None, None
    try:
        vector = embed_query(body.text, _limit(new_searches, request))
    except public.VisitorLimit:
        warning = f"You've made {public.SEARCHES_PER_HOUR} new searches in the past hour, so only keyword results are shown. The examples still work."
    except (Exception, SystemExit) as error:  # keyword search still works without Voyage
        _log("Embedding failed", error)
        warning = "Couldn't use the embedding service, so only keyword results are shown."
        if not public.PUBLIC:
            warning += " Details are in the server log."
    return {"repo": index.repo, "commit": index.commit, "warning": warning, **index.search(body.text, vector)}


def _limit(limit: public.HourlyLimit, request: Request):
    """Counts a visitor's new requests on the public site; stored answers never reach it."""
    if not public.PUBLIC:
        return None
    who = public.visitor(request.headers, request.client.host)
    return public.once(lambda: limit.use(who))


def _log(what: str, error: BaseException):
    # A service's error could repeat what a visitor pasted, so the public site logs only its type.
    log.warning("%s: %s", what, type(error).__name__ if public.PUBLIC else error)


class Busy(RuntimeError):
    pass


def _explain(error: BaseException) -> str:
    if isinstance(error, Busy):
        return "Other investigations are still running. Try again in a minute."
    if isinstance(error, public.VisitorLimit):
        return f"You've started {public.INVESTIGATIONS_PER_HOUR} new investigations in the past hour. Try again later. The examples still work."
    if public.PUBLIC:
        if isinstance(error, SpendingCap):
            return "This demo has reached its spending limit for now. The examples still work, and so does search."
        return "The investigator didn't answer. Try again in a minute."
    if isinstance(error, SpendingCap):
        return "The project's OpenAI spending cap is reached, so nothing more was sent."
    if isinstance(error, SystemExit):  # a missing key
        return "Investigate needs an OpenAI key and a Voyage key in the .env file."
    return "The investigator didn't answer. Try again, or check the server log."


@app.post("/api/investigate")
def investigate(body: Search, request: Request) -> StreamingResponse:
    """One JSON object per line: each step as it starts, then a result or an error."""
    index = indexes.get(body.repo)
    if index is None:
        raise HTTPException(404, "That repository isn't indexed.")
    events: queue.Queue[dict | None] = queue.Queue()
    before_send = _limit(new_investigations, request)
    llm = LLM(attempts=2, limits=public.SPENDING if public.PUBLIC else None, before_send=before_send)

    def work():  # in its own thread, so an answer that was paid for is cached even if the visitor leaves
        try:
            if not investigating.acquire(blocking=False):
                events.put({"step": "wait", "detail": ""})
                if not investigating.acquire(timeout=MAX_WAIT):
                    raise Busy
            try:
                for event in index.investigate(llm, body.text, lambda text: embed_query(text, before_send)):
                    events.put(event)
            finally:
                investigating.release()
        except (Exception, SystemExit) as error:
            _log("Investigation failed", error)
            events.put({"error": _explain(error)})
        finally:
            events.put(None)

    threading.Thread(target=work, daemon=True).start()
    return StreamingResponse((json.dumps(e) + "\n" for e in iter(events.get, None)), media_type="application/x-ndjson")


@app.get("/api/examples/{example_id}/fix")
def fix(example_id: str) -> dict:
    example = examples.get(example_id)
    if example is None:
        raise HTTPException(404, "Unknown example.")
    return {"files": example["gold"], "functions": example["functions"], "url": f"https://github.com/{example['repo']}/commit/{example['fix_commit']}"}


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))


def serve(port: int):
    import uvicorn
    needed = ["examples.json"] + ["seed.json"] * public.PUBLIC + [f"{r.replace('/', '__')}.npy" for r in REPOS]
    if not all((INDEX_DIR / name).exists() for name in needed):
        raise SystemExit("No demo index yet: run `uv run bugloc demo-index` first.")
    if public.PUBLIC and not public.HOSTS:
        raise SystemExit("BUGLOC_HOSTS must name the site's address in public mode.")
    uvicorn.run(app, host="0.0.0.0" if public.PUBLIC else "127.0.0.1", port=port, access_log=not public.PUBLIC)
