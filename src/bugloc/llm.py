"""Structured OpenAI calls with a response cache and a hard spending cap."""
import hashlib
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from .data import STATE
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
                 max_spend: float = float("inf"), limits: dict[str, float] | None = None, before_send=None):
        """`limits` replaces MAX_SPEND with dollars per UTC "day" and "month". `before_send` may raise to stop a new request."""
        path = path or STATE / "llm" / "cache.sqlite"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, answer TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS spend (dollars REAL, day TEXT)")
        if "day" not in {row[1] for row in self.db.execute("PRAGMA table_info(spend)")}:
            self.db.execute("ALTER TABLE spend ADD COLUMN day TEXT")  # records from before spending was dated
        self.lock = threading.Lock()
        self.reserved = 0.0
        self.client = client
        self.attempts = attempts
        self.max_spend = max_spend  # an optional tighter limit; otherwise MAX_SPEND applies
        self.limits, self.before_send = limits, before_send

    def spent(self, period: str = "") -> float:
        """Dollars spent this UTC "day" or "month", or in all."""
        since = {"": "", "day": " WHERE day = date('now')", "month": " WHERE day >= date('now', 'start of month')"}[period]
        return self.db.execute("SELECT COALESCE(SUM(dollars), 0) FROM spend" + since).fetchone()[0]

    def _check_room(self, worst: float):
        caps = self.limits if self.limits is not None else {"": min(self.max_spend, MAX_SPEND)}
        for period, cap in caps.items():
            if (spent := self.spent(period)) + self.reserved + worst > cap:
                raise SpendingCap(f"Stopped at ${spent:.2f}: the next call could pass the ${cap:.2f} cap{period and ' for the ' + period}.")

    @staticmethod
    def _body(instructions: str, text: str, name: str, schema: dict, effort: str) -> dict:
        return {"model": MODEL, "instructions": instructions, "input": text, "reasoning": {"effort": effort},
                "max_output_tokens": MAX_OUTPUT_TOKENS, "store": False,
                "text": {"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}}}

    def key(self, instructions: str, text: str, name: str, schema: dict, effort: str = EFFORT) -> str:
        """What an answer to this request is stored under."""
        return hashlib.sha256(json.dumps(self._body(instructions, text, name, schema, effort), sort_keys=True).encode()).hexdigest()

    def remember(self, answers: dict[str, dict]):
        with self.lock, self.db:
            self.db.executemany("INSERT OR IGNORE INTO responses VALUES (?, ?)", [(k, json.dumps(a)) for k, a in answers.items()])

    def ask(self, instructions: str, text: str, name: str, schema: dict, effort: str = EFFORT) -> dict:
        """The model's JSON answer, from the cache when this exact request was made before."""
        body = self._body(instructions, text, name, schema, effort)
        key = self.key(instructions, text, name, schema, effort)
        # A token is at least one byte, so this can't underestimate.
        size = len(json.dumps(body).encode())
        worst = (size * PRICE["input"] + MAX_OUTPUT_TOKENS * PRICE["output"]) / 1e6
        with self.lock:
            row = self.db.execute("SELECT answer FROM responses WHERE key = ?", (key,)).fetchone()
            if row:
                return json.loads(row[0])
            self._check_room(worst)
            if self.before_send:
                self.before_send()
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
                    self.db.execute("INSERT INTO spend (dollars, day) VALUES (?, date('now'))", (dollars,))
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
