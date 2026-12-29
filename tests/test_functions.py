import subprocess

import pytest

from bugloc.functions import apply_hunks, changed_functions, file_patches

OLD = '''import os

def one():
    return 1

class A:
    x = 1

    def two(self):
        a = 1
        return a

    def three(self):
        return 3
'''


def patch_for(tmp_path, new):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "m.py").write_text(OLD)
    (tmp_path / "b" / "m.py").write_text(new)
    return subprocess.run(["git", "diff", "--no-index", "--no-prefix", "a/m.py", "b/m.py"], cwd=tmp_path, capture_output=True, text=True).stdout


@pytest.mark.parametrize("change,expected", [
    (("return 1", "return 2"), {"one"}),
    (("        a = 1\n", "        a = 1\n        a += 1\n"), {"A.two"}),              # insertion only
    (("        return 3\n", "        return 3\n        # end\n"), {"A.three"}),         # appended at the end
    (("    def three", "    def new(self):\n        return 0\n\n    def three"), set()),  # only a new function
    (("    x = 1", "    x = 2"), set()),                                                # class level
    (("import os", "import sys"), set()),                                               # module level
    (("    def three(self):\n        return 3\n", ""), {"A.three"}),                    # deleted
])
def test_changed_functions(tmp_path, change, expected):
    new = OLD.replace(*change)
    hunks = file_patches(patch_for(tmp_path, new))["m.py"]
    assert apply_hunks(OLD, hunks)[0] == new
    assert changed_functions("m.py", OLD, hunks) == {("m.py", n) for n in expected}


def test_mismatched_patch_is_rejected(tmp_path):
    hunks = file_patches(patch_for(tmp_path, OLD.replace("return 1", "return 2")))["m.py"]
    with pytest.raises(ValueError):
        apply_hunks(OLD.replace("return 1", "return 9"), hunks)


def test_shifted_patch_still_lands_on_the_right_function(tmp_path):
    hunks = file_patches(patch_for(tmp_path, OLD.replace("return 3", "return 4")))["m.py"]
    assert changed_functions("m.py", "# extra\n# lines\n" + OLD, hunks) == {("m.py", "A.three")}
