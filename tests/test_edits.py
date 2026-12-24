"""Edit blocks: every find matches exactly once, in order, all or nothing."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

OLD = "def a():\n    return 1\n\n\ndef b():\n    return 2\n"


def _block(find: str, replace: str, closed: bool = True):
    from tailorbird.edits import EditBlock

    return EditBlock(f"=== FIND ===\n{find}=== REPLACE ===\n{replace}", closed)


def _raw(text: str):
    from tailorbird.edits import EditBlock

    return EditBlock(text, True)


def _apply(old: str, *blocks):
    from tailorbird.edits import apply_edits

    return apply_edits("pkg/a.py", old, blocks)


class Applied(unittest.TestCase):
    def _gives(self, old: str, new: str, *blocks) -> None:
        done = _apply(old, *blocks)
        self.assertEqual(done.problems, ())
        self.assertEqual(done.text, new)

    def test_only_the_found_lines_change(self):
        self._gives(OLD, OLD.replace("return 2", "return 3"), _block("    return 2\n", "    return 3\n"))

    def test_a_replacement_may_be_longer_shorter_or_empty(self):
        for replace, new in (("x\ny\nz\n", "a\nx\ny\nz\nd\n"), ("x\n", "a\nx\nd\n"), ("", "a\nd\n")):
            with self.subTest(replace=replace):
                self._gives("a\nb\nc\nd\n", new, _block("b\nc\n", replace))

    def test_blocks_apply_in_order_each_on_the_result_of_the_one_before(self):
        self._gives("a\nb\n", "a\nz\n", _block("b\n", "y\n"), _block("y\n", "z\n"))

    def test_an_earlier_block_can_make_a_later_find_unique(self):
        self._gives("k\n1\nk\n2\n", "K\n1\nq\n2\n", _block("k\n1\n", "K\n1\n"), _block("k\n", "q\n"))

    def test_text_that_looks_like_a_pattern_is_taken_literally(self):
        self._gives("a.*\nabc\n", "\\1 \\g<0>\nabc\n", _block("a.*\n", "\\1 \\g<0>\n"))

    def test_a_blank_line_is_part_of_the_match(self):
        self._gives("a\n\nb\n", "a\nb\n", _block("a\n\nb\n", "a\nb\n"))

    def test_blank_lines_around_the_parts_of_a_block_are_not_trimmed_from_the_replacement(self):
        self._gives("a\nb\n", "a\n\nc\n\n", _block("b\n", "\nc\n\n"))

    def test_the_whole_file_can_be_replaced(self):
        self._gives("a\nb\n", "c\n", _block("a\nb\n", "c\n"))


class Endings(unittest.TestCase):
    """What the answer never has to say: the file's own line endings and its missing final newline."""

    def test_byte_for_byte(self):
        rows = {
            "windows endings stay, whatever the answer uses":
                ("a\r\nb\r\nc\r\n", "b\n", "x\ny\n", "a\r\nx\r\ny\r\nc\r\n"),
            "an answer with windows endings matches a unix file":
                ("a\nb\nc\n", "b\r\n", "x\r\n", "a\nx\nc\n"),
            "a missing final newline is matched and stays missing":
                ("a\nb", "b\n", "x\n", "a\nx"),
            "a line added at the end of such a file ends the line before it":
                ("a\nb", "b\n", "b\nc\n", "a\nb\nc"),
            "and so in a windows file":
                ("a\r\nb", "b\n", "b\nc\n", "a\r\nb\r\nc"),
            "the last line removed, the final newline still missing":
                ("a\nb", "b\n", "", "a"),
            "every line removed from such a file":
                ("a", "a\n", "", ""),
            "an edit elsewhere leaves the end alone":
                ("a\nb", "a\n", "x\n", "x\nb"),
            "mixed endings: lines the edit only quotes keep theirs":
                ("a\r\nb\nc\r\nd\n", "a\nb\nc\n", "a\nx\nc\n", "a\r\nx\nc\r\nd\n"),
            "a one-line file without a newline":
                ("a", "a\n", "b\nc\n", "b\nc"),
            "other separators are content, not line ends":
                ("a\x0cb\u2028c\rd\ne\n", "e\n", "f\n", "a\x0cb\u2028c\rd\nf\n"),
        }
        for name, (old, find, replace, new) in rows.items():
            with self.subTest(name):
                done = _apply(old, _block(find, replace))
                self.assertEqual(done.problems, ())
                self.assertEqual(done.text, new)


class Refused(unittest.TestCase):
    def _problem(self, old: str, *blocks) -> str:
        done = _apply(old, *blocks)
        self.assertIsNone(done.text)
        self.assertEqual(len(done.problems), 1, done.problems)
        self.assertIn("'pkg/a.py'", done.problems[0])
        return done.problems[0]

    def test_a_find_that_is_not_there_names_the_block_and_how_it_starts(self):
        problem = self._problem(OLD, _block("def b():\n", "def c():\n"), _block("nope()\nmore\n", "x\n"))
        self.assertIn("edit 2", problem)
        self.assertIn("0 times", problem)
        self.assertIn("nope()", problem)

    def test_a_find_that_matches_several_times_gives_the_count(self):
        problem = self._problem("k\nk\nx\nk\n", _block("k\n", "q\n"))
        self.assertIn("edit 1", problem)
        self.assertIn("3 times", problem)

    def test_matches_that_overlap_are_counted(self):
        self.assertIn("2 times", self._problem("k\nk\nk\n", _block("k\nk\n", "q\n")))

    def test_part_of_a_line_is_no_match(self):
        for old in ("max = 1\n", "x = 10\n", "    x = 1\n", "x = 1 \n"):
            with self.subTest(old=old):
                self.assertIn("0 times", self._problem(old, _block("x = 1\n", "x = 2\n")))

    def test_an_empty_find(self):
        for find in ("", "\n", "  \n\n"):
            with self.subTest(find=find):
                self.assertIn("finds nothing", self._problem("a\n\nb\n", _block(find, "x\n")))

    def test_a_change_that_changes_nothing(self):
        for replace in ("b\n", "b\r\n"):
            with self.subTest(replace=replace):
                self.assertIn("changes nothing", self._problem("a\nb\n", _block("b\n", replace)))

    def test_edits_that_undo_each_other(self):
        for old in ("a\nb\n", "a\nb", "a\r\nb"):
            with self.subTest(old=old):
                self.assertIn("unchanged", self._problem(old, _block("b\n", "c\n"), _block("c\n", "b\n")))

    def test_no_blocks_at_all(self):
        self.assertIn("unchanged", self._problem("a\nb\n"))

    def test_an_unclosed_block(self):
        self.assertIn("no END EDIT line", self._problem("a\nb\n", _block("b\n", "c\n", closed=False)))

    def test_a_block_without_exactly_one_find_and_then_one_replace(self):
        rows = {
            "no replace": "=== FIND ===\nb\n",
            "no find": "=== REPLACE ===\nc\n",
            "neither": "b\nc\n",
            "nothing": "",
            "the wrong way round": "=== REPLACE ===\nc\n=== FIND ===\nb\n",
            "two finds": "=== FIND ===\na\n=== FIND ===\nb\n=== REPLACE ===\nc\n",
            "two replaces": "=== FIND ===\nb\n=== REPLACE ===\nc\n=== REPLACE ===\nd\n",
            "text before the find": "change b:\n=== FIND ===\nb\n=== REPLACE ===\nc\n",
        }
        for name, text in rows.items():
            with self.subTest(name):
                self.assertIn("one FIND part and then one REPLACE part", self._problem("a\nb\n", _raw(text)))

    def test_blank_lines_before_the_find_do_no_harm(self):
        done = _apply("a\nb\n", _raw("\n=== FIND ===\r\nb\n=== REPLACE ===\r\nc\n"))
        self.assertEqual((done.text, done.problems), ("a\nc\n", ()))

    def test_one_bad_block_and_there_is_no_text_and_every_bad_block_is_named(self):
        done = _apply("a\nb\n", _block("p\n", "x\n"), _block("a\n", "z\n"), _block("q\n", "x\n"))
        self.assertIsNone(done.text)
        self.assertEqual(len(done.problems), 2)
        self.assertIn("edit 1", done.problems[0])
        self.assertIn("edit 3", done.problems[1])


class Diffs(unittest.TestCase):
    """A diff that the ordinary tools apply, and that gives the new file byte for byte."""

    ROWS = {
        "a changed line": ("a\nb\nc\n", "a\nx\nc\n"),
        "two places far apart": ("".join(f"{n}\n" for n in range(40)), "x\n" + "".join(f"{n}\n" for n in range(1, 39))),
        "windows endings": ("a\r\nb\r\nc\r\n", "a\r\nx\r\nc\r\n"),
        "no final newline, before and after": ("a\nb", "a\nx"),
        "no final newline, untouched": ("a\nb", "x\nb"),
        "other separators": ("a\x0cb\u2028c\nd\n", "a\x0cb\u2028c\ne\n"),
        "emptied": ("a\nb\n", ""),
        "an empty file filled": ("", "a\nb\n"),
        "a new file": (None, "a\nb"),
        "a new empty file": (None, ""),
        "lines that look like a diff": ("-- a\n++ b\n", "-- x\n++ b\n@@ c\n"),
    }

    def _applies(self, *command: str, skip=()) -> None:
        from tailorbird.edits import file_diff

        if shutil.which(command[0]) is None:
            self.skipTest(f"{command[0]} is not installed")
        for path in ("pkg/a.py", "with space/\u00e9.txt"):
            for name, (old, new) in self.ROWS.items():
                if (name, path) in skip:
                    continue
                with self.subTest(name, path=path), tempfile.TemporaryDirectory() as folder:
                    target = Path(folder) / path
                    target.parent.mkdir()
                    if old is not None:
                        target.write_bytes(old.encode("utf-8"))
                    done = subprocess.run([*command], cwd=folder, input=file_diff(path, old, new).encode("utf-8"),
                                          capture_output=True, timeout=30)
                    self.assertEqual(done.returncode, 0, done.stderr)
                    self.assertEqual(target.read_bytes(), new.encode("utf-8"))

    def test_git_applies_it(self) -> None:
        self._applies("git", "apply", "-")

    def test_patch_applies_it(self) -> None:
        # The one thing it cannot do, with git's own diffs either: such a file has no line to read its name from.
        self._applies("patch", "-p1", "--binary", "--silent", skip={("a new empty file", "with space/\u00e9.txt")})

    def test_only_what_changed_and_three_lines_around_it(self) -> None:
        from tailorbird.edits import file_diff

        old = "".join(f"line{n}\n" for n in range(20))
        text = file_diff("a.py", old, old.replace("line10\n", "new\n"))
        self.assertIn("\n-line10\n+new\n", text)
        self.assertIn(" line7\n", text)
        self.assertNotIn("line6", text)


if __name__ == "__main__":
    unittest.main()
