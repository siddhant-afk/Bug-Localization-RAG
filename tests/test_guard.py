import subprocess

import pytest

from bugloc.data import load_issues
from bugloc.guard import TestSetLocked, check_test_unlocked


def git(root, *args):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                   check=True, capture_output=True)


@pytest.mark.parametrize("split", ["test", "recent"])
def test_held_out_sets_unlock_only_with_committed_settings_and_no_results(tmp_path, split):
    git(tmp_path, "init")
    (tmp_path / "configs").mkdir()
    frozen = tmp_path / "configs" / "frozen.yaml"
    frozen.write_text("a: 1\n")
    with pytest.raises(TestSetLocked, match="not committed"):
        check_test_unlocked(tmp_path)
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "freeze")
    assert len(check_test_unlocked(tmp_path)) == 40
    frozen.write_text("a: 2\n")
    with pytest.raises(TestSetLocked, match="Uncommitted"):
        check_test_unlocked(tmp_path)
    git(tmp_path, "checkout", "configs/frozen.yaml")
    (tmp_path / "results" / split).mkdir(parents=True)
    with pytest.raises(TestSetLocked, match="once"):
        check_test_unlocked(tmp_path)


def test_test_gold_is_not_loaded_by_default():
    issues = load_issues("test")
    assert len(issues) == 300 and all(i.gold is None for i in issues)
