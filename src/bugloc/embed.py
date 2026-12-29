"""Voyage embeddings with a local cache keyed by content hash."""
import hashlib
import os
import sqlite3
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait

import httpx
import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from .data import DATA, ROOT, STATE, load_issues
from .snapshots import RepoIndex, ensure_clone

MODEL, DIM = "voyage-code-4", 1024
TOKENIZER = ("MongoDB/voyage-code-4", "ac780b405e54ff8b3aff681270e0e03840fed2f3")
URL = "https://api.voyageai.com/v1/embeddings"
MAX_BATCH_TOKENS, MAX_BATCH_TEXTS, CONCURRENCY = 80_000, 500, 4
# Of the 200M free tokens, 140M are for this machine and 50M for the public site.
TOKEN_BUDGET = int(os.environ.get("BUGLOC_VOYAGE_TOKENS", 140_000_000))


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Matrix:
    def __init__(self, position: dict[str, int], values: np.ndarray):
        self.position, self.values = position, values

    def rows(self, hashes: list[str]) -> np.ndarray:
        return self.values[[self.position[h] for h in hashes]]


class VectorStore:
    def __init__(self, path=None):
        path = path or STATE / "vectors" / f"{MODEL}-{DIM}.sqlite"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60)
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors (kind TEXT, hash TEXT, vector BLOB, PRIMARY KEY (kind, hash))")
        self.db.execute("CREATE TABLE IF NOT EXISTS usage (tokens INTEGER)")

    def have(self, kind: str) -> set[str]:
        return {h for h, in self.db.execute("SELECT hash FROM vectors WHERE kind = ?", (kind,))}

    def tokens_used(self) -> int:
        return self.db.execute("SELECT COALESCE(SUM(tokens), 0) FROM usage").fetchone()[0]

    def add(self, kind: str, hashes: list[str], vectors: np.ndarray, tokens: int):
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)",
                                [(kind, h, v.astype(np.float16).tobytes()) for h, v in zip(hashes, vectors)])
            self.db.execute("INSERT INTO usage VALUES (?)", (tokens,))

    def get(self, kind: str, hashes: list[str]) -> np.ndarray:
        """Unit-length float32 vectors in the order asked for."""
        out = np.empty((len(hashes), DIM), dtype=np.float32)
        for i, h in enumerate(hashes):
            row = self.db.execute("SELECT vector FROM vectors WHERE kind = ? AND hash = ?", (kind, h)).fetchone()
            if row is None:
                raise RuntimeError(f"Missing {kind} vector {h}: run `bugloc embed` first.")
            out[i] = np.frombuffer(row[0], dtype=np.float16)
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def repo_matrix(self, index: RepoIndex, commits: list[str]) -> Matrix:
        hashes = sorted({c.content_hash for commit in commits for e in index.snapshot(commit) for c in index.files[e]})
        return Matrix({h: i for i, h in enumerate(hashes)}, self.get("document", hashes))

    def queries(self, texts: list[str]) -> np.ndarray:
        return self.get("query", [text_hash(t) for t in texts])


def _repo_texts(repo: str, commits: list[str]) -> tuple[str, dict[str, str], int]:
    """Unique chunk texts across snapshots, and how many chunks there were before dedup."""
    index = RepoIndex(repo)
    texts, total = {}, 0
    for commit in commits:
        for entry in index.snapshot(commit):
            total += len(index.files[entry])
            for c in index.files[entry]:
                texts[c.content_hash] = c.embed_text
    index.save()
    return repo, texts, total


def env_key(name: str) -> str:
    """A key from the environment or .env."""
    value = os.environ.get(name, "")
    env = ROOT / ".env"
    if not value and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith(f"{name}="):
                value = line.split("=", 1)[1].strip().strip("\"'")
    if not value:
        raise SystemExit(f"No key found: put {name}=... in .env")
    return value


def _request(client: httpx.Client, kind: str, texts: list[str], attempts: int = 8) -> tuple[np.ndarray, int]:
    body = {"input": texts, "model": MODEL, "input_type": kind, "output_dimension": DIM, "truncation": True}
    for attempt in range(attempts):
        try:
            response = client.post(URL, json=body)
        except httpx.TransportError:
            response = None
        if response is not None and response.status_code == 200:
            data = response.json()
            rows = sorted(data["data"], key=lambda d: d["index"])
            if len(rows) != len(texts):
                raise RuntimeError(f"Voyage returned {len(rows)} vectors for {len(texts)} texts")
            return np.array([r["embedding"] for r in rows], dtype=np.float32), data["usage"]["total_tokens"]
        if response is not None and response.status_code != 429 and response.status_code < 500:
            raise RuntimeError(f"Voyage error {response.status_code}: {response.text[:500]}")
        time.sleep(min(2 ** attempt, 60))
    raise RuntimeError(f"Voyage kept failing after {attempts} attempts; try again to resume from the cache.")


def embed_texts(kind: str, texts: list[str], attempts: int = 8, before_send=None) -> np.ndarray:
    """Vectors for a few texts, sending only those that aren't stored yet. `before_send` may raise to stop that."""
    store = VectorStore()
    try:
        have = store.have(kind)
        missing = list({text_hash(t): t for t in texts if text_hash(t) not in have}.items())
        # A token is at least one byte, so this can't underestimate.
        if store.tokens_used() + sum(len(t.encode()) for _, t in missing) > TOKEN_BUDGET:
            raise RuntimeError("The Voyage token budget is used up.")
        if missing:
            if before_send:
                before_send()
            with httpx.Client(headers={"Authorization": f"Bearer {env_key('VOYAGE_API_KEY')}"}, timeout=60) as client:
                for batch in batches([(h, t, len(t.encode())) for h, t in missing]):
                    vectors, tokens = _request(client, kind, [t for _, t, _ in batch], attempts)
                    store.add(kind, [h for h, _, _ in batch], vectors, tokens)
        return store.get(kind, [text_hash(t) for t in texts])
    finally:
        store.db.close()


def embed_query(text: str, before_send=None) -> np.ndarray:
    return embed_texts("query", [text], attempts=2, before_send=before_send)[0]


def batches(items: list[tuple[str, str, int]]):
    """Group (hash, text, tokens) within the per-request limits."""
    batch, size = [], 0
    for item in items:
        if batch and (size + item[2] > MAX_BATCH_TOKENS or len(batch) >= MAX_BATCH_TEXTS):
            yield batch
            batch, size = [], 0
        batch.append(item)
        size += item[2]
    if batch:
        yield batch


def prepare(split: str, send: bool):
    """Count the tokens still to embed for a split and, if asked, embed them."""
    issues = load_issues(split)
    commits = defaultdict(list)
    for i in issues:
        commits[i.repo].append(i.commit)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(ensure_clone, commits))

    store = VectorStore()
    tokenizer = Tokenizer.from_file(hf_hub_download(TOKENIZER[0], "tokenizer.json", revision=TOKENIZER[1],
                                                    token=False, cache_dir=DATA / "hf"))
    pending = {"document": {}, "query": {text_hash(i.text): i.text for i in issues}}
    raw = 0
    with ProcessPoolExecutor(4) as pool:
        for repo, texts, total in pool.map(_repo_texts, commits, commits.values()):
            print(f"{repo:<30}{len(commits[repo]):>4} snapshots{total:>11,} chunks{len(texts):>9,} unique")
            raw += total
            pending["document"].update(texts)
    unique = len(pending["document"])
    print(f"{'total':<30}{'':>14}{raw:>11,} chunks{unique:>9,} unique ({1 - unique / raw:.1%} avoided by hashing)")

    work = []
    for kind, texts in pending.items():
        have = store.have(kind)
        missing = [(h, t) for h, t in texts.items() if h not in have]
        counts = []
        for i in range(0, len(missing), 5000):
            counts += [len(e.ids) for e in tokenizer.encode_batch([t for _, t in missing[i:i + 5000]])]
        items = [(h, t, n) for (h, t), n in zip(missing, counts)]
        print(f"{kind}: {len(items):,} to embed, {sum(counts):,} tokens, longest {max(counts, default=0):,}")
        work += [(kind, b) for b in batches(items)]
    need, used = sum(n for _, b in work for _, _, n in b), store.tokens_used()
    print(f"Tokens needed: {need:,}. Used so far: {used:,}. Budget: {TOKEN_BUDGET:,}.")
    if not send or not work:
        return
    if used + need > TOKEN_BUDGET:
        raise SystemExit("That would go over the token budget, so nothing was sent.")

    start, done = time.time(), 0
    headers = {"Authorization": f"Bearer {env_key('VOYAGE_API_KEY')}"}
    with httpx.Client(headers=headers, timeout=120) as client, ThreadPoolExecutor(CONCURRENCY) as pool:
        queue, running = iter(work), {}
        while True:
            while len(running) < CONCURRENCY and (job := next(queue, None)):
                running[pool.submit(_request, client, job[0], [t for _, t, _ in job[1]])] = job
            if not running:
                break
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                kind, batch = running.pop(future)
                vectors, tokens = future.result()
                store.add(kind, [h for h, _, _ in batch], vectors, tokens)
                done += 1
                if done % 20 == 0 or done == len(work):
                    print(f"{done}/{len(work)} batches, {time.time() - start:.0f}s", flush=True)
