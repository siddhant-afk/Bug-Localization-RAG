"""Checks that must pass before the held-out sets may be scored."""
import subprocess
from pathlib import Path

from .data import HELD_OUT, ROOT


class TestSetLocked(RuntimeError):
    __test__ = False


def check_test_unlocked(root: Path = ROOT) -> str:
    """Return the commit being evaluated, or raise if held-out sets must stay locked."""
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)

    for split in HELD_OUT:
        if (root / "results" / split).exists():
            raise TestSetLocked(f"results/{split} already exists: held-out sets are scored once.")
    if git("ls-files", "--error-unmatch", "configs/frozen.yaml").returncode:
        raise TestSetLocked("configs/frozen.yaml is not committed.")
    if git("status", "--porcelain").stdout.strip():
        raise TestSetLocked("Uncommitted changes: commit the exact code and settings first.")
    return git("rev-parse", "HEAD").stdout.strip()
