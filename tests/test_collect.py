import pytest

from bugloc import collect


def test_closed_issues():
    f = lambda t: collect.closed_issues("a/b", t)
    assert f("Fixes #12, closes: #13") == {12, 13}
    assert f("resolves https://github.com/a/b/issues/7 and see #9") == {7}
    assert f("<!-- Fixes #1 --> related to #2, other/repo#3, fixes other/repo#4") == set()
    assert f("fixes a/b#5") == {5}


@pytest.mark.parametrize("changes,expected", [
    ([("M", "src/a.py"), ("M", "tests/test_a.py"), ("A", "changelog/1.rst")], "src/a.py"),
    ([("M", "src/_pytest/a.py"), ("M", "testing/test_a.py")], "src/_pytest/a.py"),
    ([("M", "src/a.py")], None),                                              # no test
    ([("M", "a.py"), ("M", "b.py"), ("M", "tests/test_a.py")], None),         # two source files
    ([("M", "a.py"), ("A", "b.py"), ("M", "tests/test_a.py")], None),         # adds a source file
    ([("A", "a.py"), ("A", "tests/test_a.py")], None),
])
def test_single_source_file(changes, expected):
    assert collect.single_source_file(changes) == expected


def test_pr_number():
    assert collect._pr_number("Merge pull request #12 from x/y") == 12
    assert collect._pr_number("Fix it (#3) (#45)") == 45
    assert collect._pr_number("Fix #9 directly") is None
