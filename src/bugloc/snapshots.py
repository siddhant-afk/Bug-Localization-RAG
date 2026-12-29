"""Read repositories at a given commit from bare clones, without checkouts."""
import pickle
import subprocess
from pathlib import PurePosixPath

from .chunking import CHUNKER_VERSION, MAX_CHARS, Chunk, chunk_source
from .data import DATA


def is_test_file(path: str) -> bool:
    p = PurePosixPath(path)
    return ("tests" in p.parts[:-1] or p.name.startswith("test_")
            or p.name.endswith("_test.py") or p.name == "conftest.py")


def _git(repo_dir, *args, data: bytes | None = None) -> bytes:
    return subprocess.run(["git", "-C", str(repo_dir), *args], input=data, check=True, capture_output=True).stdout


def ensure_clone(repo: str):
    target = DATA / "repos" / (repo.replace("/", "__") + ".git")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".partial")
        subprocess.run(["rm", "-rf", str(partial)], check=True)
        subprocess.run(["git", "clone", "--quiet", "--bare", f"https://github.com/{repo}.git", str(partial)], check=True)
        partial.rename(target)
    return target


class RepoIndex:
    """Chunks for every (path, blob) seen in one repo; unchanged files parse once."""

    def __init__(self, repo: str):
        self.repo = repo
        self.git_dir = ensure_clone(repo)
        self.cache_path = DATA / "chunks" / f"{repo.replace('/', '__')}-v{CHUNKER_VERSION}-{MAX_CHARS}.pkl"
        self.files: dict[tuple[str, str], list[Chunk]] = {}
        if self.cache_path.exists():
            self.files = pickle.loads(self.cache_path.read_bytes())
        self._dirty = False

    def snapshot(self, commit: str) -> list[tuple[str, str]]:
        """(path, blob) for each candidate file at commit, with chunks loaded."""
        try:
            _git(self.git_dir, "cat-file", "-e", f"{commit}^{{commit}}")
        except subprocess.CalledProcessError:
            _git(self.git_dir, "fetch", "--quiet", "origin", commit)
        entries = []
        for line in _git(self.git_dir, "ls-tree", "-r", "-z", commit).decode(errors="replace").split("\0"):
            if not line:
                continue
            meta, path = line.split("\t", 1)
            mode, kind, blob = meta.split()
            if kind == "blob" and mode != "120000" and path.endswith(".py") and not is_test_file(path):
                entries.append((path, blob))
        missing = [e for e in entries if e not in self.files]
        if missing:
            out = _git(self.git_dir, "cat-file", "--batch", data="".join(b + "\n" for _, b in missing).encode())
            pos = 0
            for path, blob in missing:
                header_end = out.index(b"\n", pos)
                size = int(out[pos:header_end].split()[2])
                source = out[header_end + 1:header_end + 1 + size].decode("utf-8", errors="replace")
                pos = header_end + size + 2
                self.files[(path, blob)] = chunk_source(path, source)
            self._dirty = True
        return [e for e in entries if self.files[e]]  # empty files are not searchable

    def save(self):
        if self._dirty:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(self.files))
            tmp.rename(self.cache_path)
            self._dirty = False
