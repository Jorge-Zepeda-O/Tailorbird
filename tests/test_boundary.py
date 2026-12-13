"""A13: the boundary guard. No word on the boundary list goes out in a request, and a draft or summary
that carries one fails, saying where.

The patterns are the private list a project keeps outside its repository: one extended regex per
line, matched without regard to case, '#' lines and blank lines skipped. Several files are read as
one list. A hit names its place and the pattern's file and line, never the text it matched, so a
report can be pasted anywhere.

Everything here is made up: the word on the list is "plumtree".
"""

import tempfile
import unittest
from pathlib import Path

from tailorbird.provider import FakeProvider, ProviderError, Request

WORD = "plumtree"
PATTERNS = "# made-up list\n\nplum ?tree\n"  # the pattern sits on line 3


def _load(*paths):
    from tailorbird.boundary import load_patterns

    return load_patterns(paths)


def _error():
    from tailorbird.boundary import BoundaryError

    return BoundaryError


def _guarded(inner, patterns):
    from tailorbird.boundary import GuardedProvider

    return GuardedProvider(inner, patterns)


def _request(prompt: str, system: str = "You write files.") -> Request:
    return Request(model="made-up-model", system=system, prompt=prompt, max_tokens=100,
                   thinking_budget=0, timeout_s=10)


class _Files(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)

    def _file(self, name: str, text: str) -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path


class Loading(_Files):
    # -- one file: the pattern keeps its own line number, comments and blanks skipped -- #
    def test_pattern_keeps_its_line(self) -> None:
        source = self._file("a.txt", PATTERNS)
        hits = _load(source).scan("a plumtree here", "the prompt")
        self.assertEqual([(h.pattern_file, h.pattern_line) for h in hits], [(source, 3)])

    # -- several files are one list: each hit names the file it came from -- #
    def test_files_are_united(self) -> None:
        first = self._file("a.txt", PATTERNS)
        second = self._file("b.txt", "quince\n")
        patterns = _load(first, second)
        self.assertEqual([h.pattern_file for h in patterns.scan("quince", "x")], [second])
        self.assertEqual([h.pattern_file for h in patterns.scan("plumtree", "x")], [first])

    # -- refusals: never read as "clean" -- #
    def test_no_files_refused(self) -> None:
        with self.assertRaisesRegex(_error(), "no boundary patterns"):
            _load()

    def test_missing_file_refused(self) -> None:
        missing = self.root / "gone.txt"
        with self.assertRaisesRegex(_error(), "gone.txt"):
            _load(missing)

    def test_file_without_patterns_refused(self) -> None:
        for text in ("", "# only a comment\n\n   \n"):
            with self.subTest(text=text):
                empty = self._file("empty.txt", text)
                with self.assertRaisesRegex(_error(), "empty.txt.*no patterns"):
                    _load(empty)

    def test_one_empty_file_among_good_ones_refused(self) -> None:
        good = self._file("a.txt", PATTERNS)
        empty = self._file("empty.txt", "# nothing\n")
        with self.assertRaisesRegex(_error(), "empty.txt"):
            _load(good, empty)

    def test_bad_pattern_refused_with_its_line(self) -> None:
        bad = self._file("bad.txt", "# c\nfine\n(unclosed\n")
        with self.assertRaisesRegex(_error(), r"bad.txt line 3"):
            _load(bad)

    def test_pattern_matching_empty_text_refused(self) -> None:
        # Such a pattern would match every line, so it is a mistake, not a strict list.
        loose = self._file("loose.txt", "x*\n")
        with self.assertRaisesRegex(_error(), r"loose.txt line 1.*empty"):
            _load(loose)


class Scanning(_Files):
    def setUp(self) -> None:
        super().setUp()
        self.patterns = _load(self._file("a.txt", PATTERNS))

    # -- clean text: no hits -- #
    def test_clean(self) -> None:
        self.assertEqual(self.patterns.scan("plum and tree, apart\nnothing", "the prompt"), ())

    # -- case does not matter -- #
    def test_case_folded(self) -> None:
        self.assertEqual(len(self.patterns.scan("PlumTree", "the prompt")), 1)

    # -- every line with a hit is named, by its line number -- #
    def test_each_line_named(self) -> None:
        hits = self.patterns.scan("ok\nplumtree\nok\nplum tree\n", "timer/count.py")
        self.assertEqual([h.place for h in hits], ["timer/count.py line 2", "timer/count.py line 4"])

    # -- a report names the place and the pattern, never the matched text -- #
    def test_report_hides_the_word(self) -> None:
        (hit,) = self.patterns.scan("x plumtree y", "the summary")
        text = str(hit)
        self.assertIn("the summary line 1", text)
        self.assertIn("a.txt line 3", text)
        self.assertNotIn(WORD, text.lower())


class Guarded(_Files):
    def setUp(self) -> None:
        super().setUp()
        self.patterns = _load(self._file("a.txt", PATTERNS))
        self.inner = FakeProvider(["answer"])
        self.calls = []
        real = self.inner.complete

        def counted(request):
            self.calls.append(request)
            return real(request)

        self.inner.complete = counted
        self.inner.passed = 0

    # -- a clean request goes through, once -- #
    def test_clean_passes(self) -> None:
        response = _guarded(self.inner, self.patterns).complete(_request("draft the counter"))
        self.assertEqual(response.text, "answer")
        self.assertEqual(len(self.calls), 1)

    # -- a hit in the prompt or the system text: refused, the inner provider never asked -- #
    def test_hit_refused_before_the_call(self) -> None:
        for request in (_request("notes: plumtree"), _request("fine", system="by PLUMTREE")):
            with self.subTest(request=request):
                with self.assertRaises(ProviderError) as caught:
                    _guarded(self.inner, self.patterns).complete(request)
                self.assertIn("boundary", str(caught.exception))
                self.assertNotIn(WORD, str(caught.exception).lower())
                self.assertEqual(self.calls, [])

    # -- the count of calls let through is the inner provider's -- #
    def test_passed_is_the_inner_count(self) -> None:
        guarded = _guarded(self.inner, self.patterns)
        self.inner.passed = 4
        self.assertEqual(guarded.passed, 4)


if __name__ == "__main__":
    unittest.main()
