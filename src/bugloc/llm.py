"""Structured OpenAI calls with a response cache and a hard spending cap."""
import hashlib
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from .data import DATA
from .embed import env_key

MODEL, EFFORT = "gpt-6-luna", "low"
PRICE = {"input": 0.10, "cached": 0.01, "output": 0.50}  # dollars per million tokens, checked 2026-12-29
MAX_SPEND = 2.11  # for the whole project: $0.11 on the rewrite agent, then up to $2 on the investigator
MAX_OUTPUT_TOKENS = 4000  # includes reasoning
URL = "https://api.openai.com/v1/responses"
CONCURRENCY = 12


class SpendingCap(RuntimeError):
    pass


def cost(usage: dict) -> float:
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
    return ((usage["input_tokens"] - cached) * PRICE["input"] + cached * PRICE["cached"]
            + usage["output_tokens"] * PRICE["output"]) / 1e6


class LLM:
    def __init__(self, path=None, client: httpx.Client | None = None, attempts: int = 6,
                 max_spend: float = float("inf")):
        path = path or DATA / "llm" / "cache.sqlite"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, answer TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS spend (dollars REAL)")
        self.lock = threading.Lock()
        self.reserved = 0.0
        self.client = client
        self.attempts = attempts
        self.max_spend = max_spend  # an optional tighter limit; MAX_SPEND always applies

    def spent(self) -> float:
        return self.db.execute("SELECT COALESCE(SUM(dollars), 0) FROM spend").fetchone()[0]

    def ask(self, instructions: str, text: str, name: str, schema: dict, effort: str = EFFORT) -> dict:
        """The model's JSON answer, from the cache when this exact request was made before."""
        body = {"model": MODEL, "instructions": instructions, "input": text, "reasoning": {"effort": effort},
                "max_output_tokens": MAX_OUTPUT_TOKENS, "store": False,
                "text": {"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}}}
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        # A token is at least one byte, so this can't underestimate.
        size = len(json.dumps(body).encode())
        worst = (size * PRICE["input"] + MAX_OUTPUT_TOKENS * PRICE["output"]) / 1e6
        with self.lock:
            row = self.db.execute("SELECT answer FROM responses WHERE key = ?", (key,)).fetchone()
            if row:
                return json.loads(row[0])
            cap = min(self.max_spend, MAX_SPEND)
            if self.spent() + self.reserved + worst > cap:
                raise SpendingCap(f"Stopped at ${self.spent():.2f}: the next call could pass the ${cap:.2f} cap.")
            self.reserved += worst
        dollars = 0.0
        try:
            reply = self._post(body)
            dollars = cost(reply["usage"])
            answer = _answer(reply)
        except httpx.TransportError:  # it may have been billed without an answer reaching us
            dollars = worst
            raise
        finally:
            with self.lock, self.db:
                self.reserved -= worst
                if dollars:
                    self.db.execute("INSERT INTO spend VALUES (?)", (dollars,))
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO responses VALUES (?, ?)", (key, json.dumps(answer)))
        return answer

    def ask_all(self, instructions: str, texts: list[str], name: str, schema: dict, effort: str = EFFORT) -> list[dict]:
        unique = list(dict.fromkeys(texts))  # asked at the same time, equal requests would miss the cache
        with ThreadPoolExecutor(CONCURRENCY) as pool:
            answers = dict(zip(unique, pool.map(lambda t: self.ask(instructions, t, name, schema, effort), unique)))
        return [answers[t] for t in texts]

    def _post(self, body: dict) -> dict:
        with self.lock:
            if self.client is None:
                self.client = httpx.Client(headers={"Authorization": f"Bearer {env_key('OPENAI_API_KEY')}"}, timeout=120)
        for attempt in range(self.attempts):
            try:
                r = self.client.post(URL, json=body)
            except httpx.ConnectError:  # nothing was sent, so nothing was billed
                r = None
            if r is not None and r.status_code == 200:
                return r.json()
            if r is not None and (r.status_code not in (429, 500, 502, 503) or "insufficient_quota" in r.text):
                raise RuntimeError(f"OpenAI error {r.status_code}: {_error(r)}")
            time.sleep(min(2 ** attempt, 30))
        raise RuntimeError("OpenAI kept failing; rerun to resume from the cache.")


def _error(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"].get("code") or response.json()["error"].get("type"))
    except (ValueError, KeyError, AttributeError):
        return "no details"  # the message can quote part of the key, so it isn't shown


def _answer(reply: dict) -> dict:
    if reply.get("status") != "completed":
        raise RuntimeError(f"Incomplete answer: {reply.get('incomplete_details')}")
    parts = [p for item in reply["output"] if item["type"] == "message" for p in item["content"]]
    if any(p["type"] == "refusal" for p in parts):
        raise RuntimeError("The model declined this request.")
    return json.loads("".join(p["text"] for p in parts if p["type"] == "output_text"))
