"""Limits for the public site. None of this applies to the demo on your own machine."""
import base64
import ipaddress
import json
import os
import threading
import time
from collections import deque

import numpy as np

from ..data import DATA

PUBLIC = os.environ.get("BUGLOC_PUBLIC") == "1"
HOSTS = [h for h in os.environ.get("BUGLOC_HOSTS", "").split(",") if h]
SPENDING = {"day": 0.10, "month": 1.00}  # dollars of OpenAI credit, for the whole site
INVESTIGATIONS_PER_HOUR, SEARCHES_PER_HOUR = 5, 30  # per visitor; stored answers don't count
MAX_BODY = 200_000  # bytes
SEED = DATA / "demo" / "seed.json"


class VisitorLimit(RuntimeError):
    pass


class HourlyLimit:
    """At most `most` uses per visitor in any hour. Kept in memory, so a restart clears it."""
    def __init__(self, most: int, clock=time.monotonic):
        self.most, self.clock = most, clock
        self.used: dict[str, deque] = {}
        self.lock = threading.Lock()

    def use(self, visitor: str):
        with self.lock:
            now = self.clock()
            for name in [n for n, times in self.used.items() if times[-1] <= now - 3600]:
                del self.used[name]
            times = self.used.setdefault(visitor, deque())
            while times and times[0] <= now - 3600:
                times.popleft()
            if len(times) >= self.most:
                raise VisitorLimit(f"limit of {self.most} an hour")
            times.append(now)


def visitor(headers, address: str) -> str:
    """Who is asking. Fly's proxy sets this header itself, so visitors can't fake it."""
    ip = ipaddress.ip_address(headers.get("fly-client-ip") or address)
    if ip.version == 6:  # one connection usually owns a whole /64
        return str(ipaddress.ip_network((ip, 64), strict=False))
    return str(ip)


def once(action):
    """Runs the action on the first call only."""
    waiting = [action]
    return lambda: waiting.pop()() if waiting else None


def build_seed(indexes: dict, examples: dict):
    """Store the answers for the example issues, so that looking at them costs nothing."""
    from ..embed import VectorStore, embed_query, text_hash
    from ..llm import LLM
    answers, queries = {}, {}

    class Recorder(LLM):
        def ask(self, *request):
            answers[self.key(*request)] = answer = super().ask(*request)
            return answer

    def embed(text):
        embed_query(text)
        [queries[text_hash(text)]] = VectorStore().queries([text])
        return queries[text_hash(text)]

    for example in examples.values():
        list(indexes[example["repo"]].investigate(Recorder(), example_text(example), embed))
    SEED.write_text(json.dumps({"answers": answers, "queries": {
        h: base64.b64encode(v.astype(np.float16).tobytes()).decode() for h, v in queries.items()}}))
    print(f"{len(answers)} answers and {len(queries)} query vectors stored in {SEED.name}")


def load_seed():
    from ..embed import VectorStore
    from ..llm import LLM
    seed = json.loads(SEED.read_text())
    LLM().remember(seed["answers"])
    VectorStore().add("query", list(seed["queries"]),
                      [np.frombuffer(base64.b64decode(v), dtype=np.float16) for v in seed["queries"].values()], 0)


def example_text(example: dict) -> str:
    """The text as a browser sends it back."""
    return example["problem_statement"].replace("\r\n", "\n").strip()
