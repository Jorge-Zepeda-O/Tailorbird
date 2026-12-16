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
        self.assertEqual([h.rule for h in hits], [f"pattern {source} line 3"])

    # -- several files are one list: each hit names the file it came from -- #
    def test_files_are_united(self) -> None:
        first = self._file("a.txt", PATTERNS)
        second = self._file("b.txt", "quince\n")
        patterns = _load(first, second)
        self.assertEqual([h.rule for h in patterns.scan("quince", "x")], [f"pattern {second} line 1"])
        self.assertEqual([h.rule for h in patterns.scan("plumtree", "x")], [f"pattern {first} line 3"])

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

    # -- A21: a name split across two adjacent lines is a hit naming both lines -- #
    def test_split_across_lines(self) -> None:
        cases = {
            "bare": ("ok\nsee plum\ntree here\n", ["the prompt lines 2-3"]),
            "behind comment markers": ("# see plum\n# tree here\n", ["the prompt lines 1-2"]),
            "in a docstring": ('    """Plum\n    tree."""\n', ["the prompt lines 1-2"]),
            "a hit inside one line is not reported again": ("plumtree\ntree\n", ["the prompt line 1"]),
            "a blank line between is no hit": ("plum\n\ntree\n", []),
            "nothing to join": ("plum and\napple tree\n", []),
        }
        for label, (text, places) in cases.items():
            with self.subTest(case=label):
                self.assertEqual([h.place for h in self.patterns.scan(text, "the prompt")], places)

    # -- A16: every drafted file is scanned, whatever its text, and named by its path in the workspace -- #
    def test_workspace_drafts_of_any_text_are_scanned_and_named_inside_the_workspace(self) -> None:
        from tailorbird.boundary import scan_workspace

        workspace = self.root / "run" / "workspace"
        (workspace / "pkg" / "deep").mkdir(parents=True)
        (workspace / "pkg" / "deep" / "accents.py").write_text("# café\nplumtree\n", encoding="utf-8")
        (workspace / "raw.txt").write_bytes(b"\xff\xfe not utf-8\nplumtree\n")
        (workspace / "plain.py").write_text("plumtree\n", encoding="utf-8")
        places = [hit.place for hit in scan_workspace(self.patterns, workspace)]
        self.assertEqual(places, ["pkg/deep/accents.py line 2", "plain.py line 1", "raw.txt line 2"])


class Handles(_Files):
    """A15: a cross-project decision handle (`word:D-n`, `word:T-n`) points into private docs.

    The check is always on. Allowed lists are optional: none means no handle is allowed, the
    strictest reading, so an empty list is never a hole. A listed handle matches exactly. A report
    never shows the handle, since it names a private project.
    """

    def setUp(self) -> None:
        super().setUp()
        self.patterns_file = self._file("a.txt", PATTERNS)

    def _with(self, *allowed_texts):
        from tailorbird.boundary import load_patterns

        allowed = [self._file(f"allowed{i}.txt", text) for i, text in enumerate(allowed_texts)]
        return load_patterns([self.patterns_file], allowed)

    # -- with no allowed list, every handle is a hit, named by place, never by the handle -- #
    def test_no_list_allows_none(self) -> None:
        # Only placeholders the repository's own scan allows appear here: the scan guards this file too.
        for text in ("see billing:D-12", "per proj:T-1", "other:D-22"):
            with self.subTest(text=text):
                (hit,) = self._with().scan(text, "the prompt")
                self.assertEqual(hit.place, "the prompt line 1")
                self.assertIn("handle", hit.rule)
                self.assertNotIn(text.split()[-1], str(hit))

    # -- a project's own bare handles and look-alikes are not cross-project handles -- #
    def test_not_handles(self) -> None:
        for text in ("D-12 and T-3", "C-26", "orchard: D-12", "orchard:X-1", "orchard:D-"):
            with self.subTest(text=text):
                self.assertEqual(self._with().scan(text, "x"), ())

    # -- an allowed handle passes, exactly: another number or case is still a hit -- #
    def test_allowed_exactly(self) -> None:
        patterns = self._with("# placeholders\n" "project:D-3\n")
        self.assertEqual(patterns.scan("see project:D-3", "x"), ())
        for text in ("project:D-33", "Project:D-3", "project:T-3"):
            with self.subTest(text=text):
                self.assertEqual(len(patterns.scan(text, "x")), 1)

    # -- several allowed lists are one -- #
    def test_lists_united(self) -> None:
        patterns = self._with("project:D-3\n", "proj:T-1\n")
        self.assertEqual(patterns.scan("project:D-3 and proj:T-1", "x"), ())

    # -- every handle on a line is judged: one allowed handle does not cover another -- #
    def test_each_handle_judged(self) -> None:
        patterns = self._with("project:D-3\n")
        self.assertEqual(len(patterns.scan("project:D-3 then billing:D-12", "x")), 1)

    # -- an empty or comment-only list allows none, and is accepted -- #
    def test_empty_list_allows_none(self) -> None:
        patterns = self._with("# nothing allowed yet\n")
        self.assertEqual(len(patterns.scan("project:D-3", "x")), 1)

    # -- refusals: a missing list, or a line that is not a handle (a typo would allow nothing) -- #
    def test_missing_list_refused(self) -> None:
        from tailorbird.boundary import load_patterns

        with self.assertRaisesRegex(_error(), "gone.txt"):
            load_patterns([self.patterns_file], [self.root / "gone.txt"])

    def test_non_handle_line_refused(self) -> None:
        for line in ("project D-3", "project:D-3 extra", "word"):
            with self.subTest(line=line):
                with self.assertRaisesRegex(_error(), r"allowed0.txt line 2"):
                    self._with(f"# c\n{line}\n")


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
