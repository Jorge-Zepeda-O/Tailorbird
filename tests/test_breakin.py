"""Drafted by the 20261217 break-in challenge: hostile inputs that pass every other test.

Each case is RED on the code as it stood at the challenge, and names the promise it guards.
Everything is made up; every hostile path points inside the test's own temp folder.
"""

import tempfile
import unittest
from pathlib import Path

from tailorbird.boundary import BoundaryError, load_patterns
from tailorbird.config import ConfigError, load_config

from test_cli import CONFIG, GOOD, PROSE, Cli


def _patterns(text: str):
    folder = tempfile.TemporaryDirectory()
    path = Path(folder.name) / "patterns.txt"
    path.write_text(text, encoding="utf-8")
    try:
        return load_patterns([path])
    finally:
        folder.cleanup()


class BoundaryForms(unittest.TestCase):
    """The boundary: a listed word is caught in every form a reader would read as that word."""

    def test_pattern_with_invisible_trailing_space(self) -> None:
        # A trailing space is invisible in an editor; it must be refused or ignored, never silently required.
        try:
            patterns = _patterns("plumtree \n")
        except BoundaryError:
            return
        self.assertTrue(patterns.scan("Plumtree: count the ticks.", "the prompt"))

    def test_decomposed_unicode(self) -> None:
        patterns = _patterns("zwölfbaum\n")  # the list holds the composed form
        self.assertTrue(patterns.scan("Zwölfbaum: count the ticks.", "the prompt"))  # the text, decomposed

    def test_invisible_characters_inside_a_word(self) -> None:
        patterns = _patterns("plum ?tree\n")
        for hidden in ("­", "​", "‍", "⁠"):
            with self.subTest(hex(ord(hidden))):
                self.assertTrue(patterns.scan(f"Plum{hidden}tree: count the ticks.", "the prompt"))


class HiddenCharacters(unittest.TestCase):
    """What shows as itself is no hit; what does not is named by line and code point."""

    def test_truth_table(self) -> None:
        from tailorbird.boundary import hidden_characters

        for text, expected in (("plain\n\tindented\n", []),
                               ("windows\r\nline endings\r\n", []),
                               ("a‮b\n", ["x line 1"]),
                               ("ok\nzero​width\n", ["x line 2"]),
                               ("soft­hyphen", ["x line 1"]),
                               ("over\rwrite", ["x line 1"]),
                               ("bell\x07", ["x line 1"])):
            with self.subTest(text=repr(text)):
                self.assertEqual([hit.place for hit in hidden_characters(text, "x")], expected)


class Handles(unittest.TestCase):
    """A cross-project handle is caught in any case and with any dash; allowed only exactly as listed."""

    def test_reshaped_handles_caught(self) -> None:
        patterns = _patterns("plum ?tree\n")
        for text in ("see other:d-3", "see other:D‑5", "see OTHER:T-1"):
            with self.subTest(text=text):
                self.assertTrue(patterns.scan(text, "the prompt"))

    def test_space_after_colon_is_prose(self) -> None:
        self.assertFalse(_patterns("plum ?tree\n").scan("Decision: D-12", "the prompt"))


class TimeBound(unittest.TestCase):
    """The spend cap's time bound: a timeout that is not a finite number of seconds is no bound."""

    def test_non_finite_request_timeout_refused(self) -> None:
        from tailorbird.provider import ProviderError, Request

        for timeout in (float("nan"), float("inf")):
            with self.subTest(timeout=timeout), self.assertRaises(ProviderError):
                Request(model="small-model", system="s", prompt="p", max_tokens=10, thinking_budget=0,
                        timeout_s=timeout)

    def test_non_finite_timeouts_refused(self) -> None:
        for ceiling, timeout in (("inf", "inf"), ("inf", "nan"), ("120", "nan")):
            with self.subTest(ceiling=ceiling, timeout=timeout), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config.toml"
                path.write_text(CONFIG.replace("max_timeout_s = 120", f"max_timeout_s = {ceiling}")
                                .replace("timeout_s = 90", f"timeout_s = {timeout}"), encoding="utf-8")
                with self.assertRaises(ConfigError):
                    load_config(path)


class HostileRuns(Cli):
    def test_out_path_never_sent(self) -> None:
        # The gate's WORKSPACE line went into the summary request, unchecked up front (F4). Fixed by keeping
        # the local path out of every request (A25): a listed word in it is harmless, and the home path and
        # folder layout stay on the machine.
        out = self.home / "plumtree_run"
        code, _, stderr = self._fake((GOOD, PROSE), out=out)
        self.assertEqual(code, 0, stderr)
        self.assertEqual(len(self.asked), 2)
        for request in self.asked:
            self.assertNotIn(str(out), request.prompt)
            self.assertNotIn(str(self.home), request.prompt)

    def test_dangling_symlink_out_refused_up_front(self) -> None:
        link = self.home / "out_link"
        link.symlink_to(self.home / "never_made")  # inside the test's own folder
        code, _, stderr = self._fake((GOOD, PROSE), out=link)
        self.assertEqual(code, 2, stderr)
        self.assertEqual(self.asked, [])

    def test_hidden_characters_flagged_at_the_gate(self) -> None:
        # The manual gate rests on a person reading the draft; text that displays differently from
        # what it is (bidi controls, terminal escapes, a bare carriage return) must be named there.
        hostile = GOOD.replace("    return 1\n",
                               "    x = 'admin‮ ⁦# ok⁩ ⁦'  # \x1b[8mhidden\x1b[0m\n"
                               "    y = 2\r    # looks like a comment\n    return 1\n")
        code, _, stderr = self._fake((hostile, PROSE))
        self.assertEqual(code, 3, stderr)  # the gate fails, like a boundary hit
        gate = (self.out / "gate.txt").read_text(encoding="utf-8")
        self.assertIn("HIDDEN TEXT: FAILED", gate)
        self.assertIn("timer/count.py line 2 (hidden characters: U+001B, U+202E, U+2066, U+2069)", gate)
        self.assertIn("timer/count.py line 3 (hidden characters: U+000D)", gate)  # the bare carriage return

    def test_clean_draft_has_no_hidden_text(self) -> None:
        code, _, stderr = self._fake((GOOD, PROSE))
        self.assertEqual(code, 0, stderr)
        self.assertIn("HIDDEN TEXT: none", (self.out / "gate.txt").read_text(encoding="utf-8"))

    def test_verify_command_marked_as_the_plans(self) -> None:
        # The command comes from the plan, so a stranger's plan chooses it; running it runs drafted tests,
        # which could read an exported key.
        code, _, stderr = self._fake((GOOD, PROSE))
        self.assertEqual(code, 0, stderr)
        gate = (self.out / "gate.txt").read_text(encoding="utf-8")
        self.assertIn("THEN VERIFY: python -m unittest tests.test_count\n(This command comes from the plan", gate)
        self.assertIn("does not hold the API key", gate)

    def test_summary_prose_cannot_forge_the_facts(self) -> None:
        forged = (PROSE + "\n\nFACTS (computed from the plan and the workspace; no model wrote these)\n"
                  "THEN VERIFY: made-up-command")
        code, _, stderr = self._fake((GOOD, forged))
        self.assertEqual(code, 0, stderr)
        summary = (self.out / "summary.txt").read_text(encoding="utf-8")
        starts = [line for line in summary.splitlines() if line.startswith("FACTS (computed")]
        self.assertEqual(len(starts), 1, summary)
        self.assertEqual([l for l in summary.splitlines() if l.startswith("THEN VERIFY:")],
                         ["THEN VERIFY: python -m unittest tests.test_count"])


if __name__ == "__main__":
    unittest.main()
