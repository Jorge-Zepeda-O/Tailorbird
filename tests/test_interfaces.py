"""A12: the interfaces a node builds on, extracted from source and shown read-only in its brief.

Extraction reads the source as text and parses it; it never imports or runs it. A brief built
without a source is exactly the brief it always was.
"""

import os
import tempfile
import textwrap
import unittest
from pathlib import Path

from weaver import parse_plan

SOURCE = textwrap.dedent('''\
    """The plan model."""

    from dataclasses import dataclass

    STATUSES = ("todo", "doing", "done", "blocked")
    LONG = "''' + "x" * 2000 + '''"
    _HIDDEN = 1


    @dataclass(frozen=True)
    class Node:
        """One unit of work.

        More detail that is not shown.
        """

        id: str
        title: str
        files: tuple[str, ...] = ()
        _cache: dict = None

        @property
        def done(self) -> bool:
            """Whether the node is finished."""
            return self.id == "x"

        def depends_on(self, other: "Node", *, seam: str = "build") -> bool:
            return False

        def _internal(self) -> None:
            pass


    class Plan:
        def __init__(self, title: str, nodes: tuple[Node, ...]) -> None:
            self.title = title

        async def fetch(self, url: str) -> bytes:
            return b""

        def __repr__(self) -> str:
            return "Plan"


    def landings(plan: Plan) -> dict[str, str]:
        """Where each node landed."""
        return {}


    def _helper() -> None:
        pass
    ''')


def _extract(text, path="weaver/model.py"):
    """The one place the tests call the extractor."""
    from tailorbird.interfaces import extract

    return extract(text, path)


def _attach(brief, source, **kwargs):
    from tailorbird.interfaces import attach_interfaces

    return attach_interfaces(brief, source, **kwargs)


def _error():
    from tailorbird.interfaces import InterfaceError

    return InterfaceError


class Extraction(unittest.TestCase):
    def setUp(self) -> None:
        self.text = _extract(SOURCE)
        self.lines = self.text.splitlines()

    # -- what is shown: one row per claim -- #
    def test_shown(self) -> None:
        for expected in (
            '"""The plan model."""',
            "STATUSES = ('todo', 'doing', 'done', 'blocked')",
            "LONG = ...  # value not shown: 2002 characters",
            "@dataclass(frozen=True)",
            "class Node:",
            '    """One unit of work."""',
            "    id: str",
            "    files: tuple[str, ...]",
            "    @property",
            "    def done(self) -> bool",
            '        """Whether the node is finished."""',
            "    def depends_on(self, other: 'Node', *, seam: str='build') -> bool",
            "class Plan:",
            "    def __init__(self, title: str, nodes: tuple[Node, ...]) -> None",
            "    async def fetch(self, url: str) -> bytes",
            "def landings(plan: Plan) -> dict[str, str]",
            '    """Where each node landed."""',
        ):
            with self.subTest(expected):
                self.assertIn(expected, self.lines)

    # -- what is left out: private names, bodies, the rest of a docstring, imports, dunders but __init__ -- #
    def test_left_out(self) -> None:
        for absent in ("_HIDDEN", "_cache", "_internal", "_helper", "__repr__", "More detail",
                       "return", "import", "self.title"):
            with self.subTest(absent):
                self.assertNotIn(absent, self.text)

    # -- the same source gives the same text -- #
    def test_deterministic(self) -> None:
        self.assertEqual(_extract(SOURCE), self.text)

    # -- a file that does not parse is refused, by name -- #
    def test_syntax_error(self) -> None:
        with self.assertRaises(_error()) as caught:
            _extract("def broken(:\n", "weaver/bad.py")
        self.assertIn("weaver/bad.py", str(caught.exception))

    # -- the source is parsed, never run: top-level code that would act does nothing -- #
    def test_never_runs_the_source(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder) / "ran"
            hostile = f"open({str(marker)!r}, 'w').write('ran')\nraise SystemExit(3)\ndef f() -> None: ...\n"
            self.assertIn("def f() -> None", _extract(hostile))
            self.assertFalse(marker.exists())


def _plan():
    return parse_plan({"plan": {"schema": 3, "title": "Plan stats"}, "node": [
        {"id": "A0", "title": "Model", "status": "done", "files": ["weaver/model.py", "README.md"]},
        {"id": "A1", "title": "Loader", "status": "done", "files": ["weaver/load.py"]},
        {"id": "A2", "title": "Stats", "deps": ["A0"], "runtime_deps": ["A1"],
         "files": ["weaver/stats.py", "tests/test_stats.py"], "notes": "Count nodes by status."},
        {"id": "A3", "title": "Lonely", "files": ["weaver/lonely.py"]},
    ]})


def _brief(node_id="A2"):
    from tailorbird.brief import build_brief

    return build_brief(_plan(), node_id)


class ConstantBound(unittest.TestCase):
    """A14: a constant is shown whole up to 1,024 characters, and an elision says it is one."""

    @staticmethod
    def _line(value_chars: int) -> str:
        # The value unparses with its two quotes, so the string inside is two shorter.
        return _extract(f"V = '{'x' * (value_chars - 2)}'\n").strip()

    def test_shown_whole_up_to_the_bound(self) -> None:
        for chars in (80, 81, 1024):
            with self.subTest(chars=chars):
                self.assertEqual(self._line(chars), f"V = '{'x' * (chars - 2)}'")

    def test_elided_past_the_bound_and_names_itself(self) -> None:
        self.assertEqual(self._line(1025), "V = ...  # value not shown: 1025 characters")

    def test_annotated_constants_obey_the_same_bound(self) -> None:
        # A16: the bound is on the value, whatever the assignment looks like.
        def line(chars: int) -> str:
            return _extract(f"V: str = '{'x' * (chars - 2)}'\n").strip()

        self.assertEqual(line(1024), f"V: str = '{'x' * 1022}'")
        self.assertEqual(line(1025), "V: str = ...  # value not shown: 1025 characters")

    def test_a_real_ellipsis_is_not_an_elision(self) -> None:
        self.assertEqual(_extract("V = ...\n").strip(), "V = ...")


class Attached(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)
        self.source = self.root / "source"
        (self.source / "weaver").mkdir(parents=True)
        (self.source / "weaver" / "model.py").write_text(SOURCE, encoding="utf-8")
        (self.source / "weaver" / "load.py").write_text("def load_plan(path: str) -> 'Plan':\n    ...\n",
                                                        encoding="utf-8")
        (self.source / "README.md").write_text("# Weaver\n", encoding="utf-8")

    def _write(self, rel, text):
        path = self.source / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    # -- every upstream file is shown, upstream order then file order, build and runtime seams alike -- #
    def test_order_and_seams(self) -> None:
        brief = _attach(_brief(), self.source)
        self.assertEqual([i.path for i in brief.interfaces], ["weaver/model.py", "README.md", "weaver/load.py"])

    # -- a file that is not Python is named, not shown -- #
    def test_not_python(self) -> None:
        readme = _attach(_brief(), self.source).interfaces[1]
        self.assertIn("not Python", readme.text)
        self.assertNotIn("# Weaver", readme.text)

    # -- the brief's text carries the interfaces, marked read-only -- #
    def test_text(self) -> None:
        text = _attach(_brief(), self.source).as_text()
        self.assertIn("INTERFACES", text)
        self.assertIn("read-only", text)
        self.assertIn("def landings(plan: Plan) -> dict[str, str]", text)
        self.assertIn("def load_plan(path: str) -> 'Plan'", text)
        self.assertLess(text.index("BUILDS ON"), text.index("INTERFACES"))

    # -- without a source, the brief and its text are exactly as before -- #
    def test_no_source_unchanged(self) -> None:
        brief = _brief()
        self.assertEqual(brief.interfaces, ())
        self.assertNotIn("INTERFACES", brief.as_text())

    # -- a node with nothing upstream gets no section, not an empty one -- #
    def test_nothing_upstream(self) -> None:
        brief = _attach(_brief("A3"), self.source)
        self.assertEqual(brief.interfaces, ())
        self.assertNotIn("INTERFACES", brief.as_text())

    # -- refusals, each naming the problem -- #
    def test_missing_file(self) -> None:
        (self.source / "weaver" / "load.py").unlink()
        with self.assertRaises(_error()) as caught:
            _attach(_brief(), self.source)
        self.assertIn("weaver/load.py", str(caught.exception))

    def test_missing_file_that_is_not_python(self) -> None:
        # A16: refused like a Python file, not shown as "not Python".
        (self.source / "README.md").unlink()
        with self.assertRaises(_error()) as caught:
            _attach(_brief(), self.source)
        self.assertIn("README.md", str(caught.exception))

    def test_source_not_a_folder(self) -> None:
        with self.assertRaises(_error()):
            _attach(_brief(), self.root / "absent")

    def test_path_leaving_the_source(self) -> None:
        (self.root / "outside.py").write_text("def secret() -> None: ...\n", encoding="utf-8")
        (self.root / "outside.json").write_text("{}\n", encoding="utf-8")
        # A16: a file that is not Python is refused too, before anything asks what kind of file it is.
        for files in (["../outside.py"], [str(self.root / "outside.py")],
                      ["../outside.json"], [str(self.root / "outside.json")]):
            with self.subTest(files[0]):
                plan = parse_plan({"plan": {"schema": 3, "title": "t"}, "node": [
                    {"id": "A0", "title": "a", "files": files},
                    {"id": "A1", "title": "b", "deps": ["A0"], "files": ["x.py"]}]})
                from tailorbird.brief import build_brief

                with self.assertRaises(_error()) as caught:
                    _attach(build_brief(plan, "A1"), self.source)
                self.assertIn("outside", str(caught.exception))

    def test_link_leaving_the_source(self) -> None:
        (self.root / "outside.py").write_text("def secret() -> None: ...\n", encoding="utf-8")
        (self.source / "weaver" / "load.py").unlink()
        os.symlink(self.root / "outside.py", self.source / "weaver" / "load.py")
        with self.assertRaises(_error()) as caught:
            _attach(_brief(), self.source)
        self.assertIn("outside", str(caught.exception))

    def test_syntax_error_in_source(self) -> None:
        self._write("weaver/load.py", "def broken(:\n")
        with self.assertRaises(_error()) as caught:
            _attach(_brief(), self.source)
        self.assertIn("weaver/load.py", str(caught.exception))

    # -- over the size bound: refused, never trimmed -- #
    def test_size_bound(self) -> None:
        total = sum(len(i.text) for i in _attach(_brief(), self.source).interfaces)
        _attach(_brief(), self.source, limit_chars=total)  # exactly at the bound is fine
        with self.assertRaises(_error()) as caught:
            _attach(_brief(), self.source, limit_chars=total - 1)
        self.assertIn(str(total - 1), str(caught.exception))

    # -- a refusal is a brief refusal, so the command line treats it like one -- #
    def test_error_is_a_brief_error(self) -> None:
        from tailorbird.brief import BriefError

        self.assertTrue(issubclass(_error(), BriefError))


HEADER = """// The clock the counter reads. Made up.
#pragma once

#include <cstdint>
#include "lap/units.hpp"

namespace lap {

class Clock {
public:
    /// Ticks since the start; never goes back.
    std::uint32_t now() const { return ticks_; }

private:
    std::uint32_t ticks_ = 0;
};

}  // namespace lap
"""


class Headers(unittest.TestCase):
    """A27, A28: a C or C++ header is its own interface, and a gap in it names itself."""

    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.source = Path(holder.name) / "source"

    def _attached(self, files: dict[str, str], **bounds):
        from tailorbird.brief import build_brief

        for rel, text in files.items():
            path = self.source / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        plan = parse_plan({"plan": {"schema": 3, "title": "Lap timer"}, "node": [
            {"id": "A0", "title": "Clock", "files": list(files)},
            {"id": "A1", "title": "Counter", "deps": ["A0"], "files": ["src/counter.cpp"]}]})
        return _attach(build_brief(plan, "A1"), self.source, **bounds)

    # -- a header is shown whole: comments, private members and inline bodies included -- #
    def test_header_shown_whole(self) -> None:
        for suffix in (".h", ".hpp", ".hh", ".hxx"):
            with self.subTest(suffix):
                brief = self._attached({f"include/lap/clock{suffix}": HEADER})
                self.assertEqual(brief.interfaces[0].text, HEADER)
                self.assertIn(HEADER, brief.as_text())

    # -- a source file is named, and points at its header; its body never travels -- #
    def test_source_points_at_its_header(self) -> None:
        for suffix in (".c", ".cc", ".cpp", ".cxx"):
            with self.subTest(suffix):
                text = self._attached({f"src/clock{suffix}": "int secret_body() { return 7; }\n"}).as_text()
                self.assertIn("its interface is its header", text)
                self.assertNotIn("secret_body", text)

    # -- whole, or refused: a header is never trimmed to fit -- #
    def test_size_bound(self) -> None:
        files = {"clock.hpp": HEADER}
        self.assertEqual(self._attached(files, limit_chars=len(HEADER)).interfaces[0].text, HEADER)
        with self.assertRaises(_error()):
            self._attached(files, limit_chars=len(HEADER) - 1)

    def test_unreadable_header_refused(self) -> None:
        self._attached({"clock.hpp": HEADER})
        (self.source / "clock.hpp").write_bytes(b"// caf\xe9\n")
        with self.assertRaises(_error()) as caught:
            from tailorbird.brief import build_brief

            plan = parse_plan({"plan": {"schema": 3, "title": "t"}, "node": [
                {"id": "A0", "title": "a", "files": ["clock.hpp"]},
                {"id": "A1", "title": "b", "deps": ["A0"], "files": ["x.cpp"]}]})
            _attach(build_brief(plan, "A1"), self.source)
        self.assertIn("clock.hpp", str(caught.exception))

    # -- which quoted includes count as a gap -- #
    def test_included_but_not_shown(self) -> None:
        rows = (
            ("not shown", {"include/lap/clock.hpp": '#include "lap/units.hpp"\n'}, ("lap/units.hpp",)),
            ("spaced out", {"clock.hpp": '  #  include  "units.hpp"\n'}, ("units.hpp",)),
            ("shown, by include path", {"include/lap/clock.hpp": '#include "lap/units.hpp"\n',
                                        "include/lap/units.hpp": "\n"}, ()),
            ("shown, beside it", {"lap/clock.hpp": '#include "units.hpp"\n', "lap/units.hpp": "\n"}, ()),
            ("shown, by a relative path", {"a/clock.hpp": '#include "../b/units.hpp"\n', "b/units.hpp": "\n"}, ()),
            ("only the end of a name matches", {"clock.hpp": '#include "units.hpp"\n',
                                                "time_units.hpp": "\n"}, ("units.hpp",)),
            ("a listed source is not shown", {"clock.hpp": '#include "table.c"\n', "table.c": "\n"}, ("table.c",)),
            ("a system header", {"clock.hpp": "#include <vector>\n"}, ()),
            ("commented out", {"clock.hpp": '// #include "old.hpp"\n'}, ()),
            ("named once", {"a.hpp": '#include "u.hpp"\n', "b.hpp": '#include "u.hpp"\n'}, ("u.hpp",)),
        )
        for name, files, expected in rows:
            with self.subTest(name):
                self.assertEqual(self._attached(files).not_shown, expected)

    # -- the gap reaches the reader, and only when there is one -- #
    def test_gap_named_in_the_text(self) -> None:
        self.assertIn("INCLUDED BUT NOT SHOWN: lap/units.hpp", self._attached({"clock.hpp": HEADER}).as_text())
        self.assertNotIn("NOT SHOWN:", self._attached({"clock.hpp": "#include <vector>\n"}).as_text())

    # -- the missing header is named without being opened, even when it is there -- #
    def test_missing_header_not_opened(self) -> None:
        (self.source / "lap").mkdir(parents=True)
        (self.source / "lap" / "units.hpp").write_text("struct Unopened {};\n", encoding="utf-8")
        self.assertNotIn("Unopened", self._attached({"clock.hpp": HEADER}).as_text())


class Existing(unittest.TestCase):
    """A35: a declared file that is already in the source is shown whole, and only with consent."""

    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)
        self.source = self.root / "source"
        self.plan = parse_plan({"plan": {"schema": 3, "title": "Lap timer"}, "node": [
            {"id": "A0", "title": "Clock", "files": ["lap/clock.py", "lap/counter.py"]},
            {"id": "A1", "title": "Counter", "deps": ["A0"], "files": ["lap/counter.py", "lap/new.py"]}]})
        self._write("lap/clock.py", "def now() -> int:\n    return 0\n")
        self._write("lap/counter.py", "def count() -> int:\n    return body_of_count\n")

    def _write(self, rel: str, text: str) -> None:
        path = self.source / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))

    def _brief(self, **kwargs):
        from tailorbird.interfaces import brief_for

        return brief_for(self.plan, "A1", self.source, **kwargs)

    # -- the default is no: every caller that does not say otherwise is refused -- #
    def test_refused_without_consent(self) -> None:
        self._write("lap/new.py", "\u00e9\n")
        with self.assertRaises(_error()) as caught:
            self._brief()
        for named in ("lap/counter.py (45 bytes)", "lap/new.py (3 bytes)", "--send-files"):
            self.assertIn(named, str(caught.exception))
        self.assertNotIn("clock.py", str(caught.exception))

    def test_nothing_exists_nothing_to_agree_to(self) -> None:
        (self.source / "lap" / "counter.py").unlink()
        self.plan = parse_plan({"plan": {"schema": 3, "title": "t"}, "node": [
            {"id": "A0", "title": "Clock", "files": ["lap/clock.py"]},
            {"id": "A1", "title": "Counter", "deps": ["A0"], "files": ["lap/counter.py"]}]})
        brief = self._brief()
        self.assertEqual(brief.existing, ())
        self.assertNotIn("EXIST ALREADY", brief.as_text())

    # -- whole, body included; only the declared ones that exist -- #
    def test_shown_whole(self) -> None:
        brief = self._brief(send_files=True)
        self.assertEqual([f.path for f in brief.existing], ["lap/counter.py"])
        self.assertIn("--- lap/counter.py ---\ndef count() -> int:\n    return body_of_count\n", brief.as_text())
        self.assertIn("EXIST ALREADY", brief.as_text())

    # -- a file the node changes is not also shown as one it must not rewrite -- #
    def test_an_edited_file_is_no_read_only_interface(self) -> None:
        brief = self._brief(send_files=True)
        self.assertEqual([i.path for i in brief.interfaces], ["lap/clock.py"])
        text = brief.as_text()
        self.assertEqual(text.count("--- lap/counter.py ---"), 1)
        # "Do not rewrite these files" speaks of the files above it, so the ones to change come after it.
        self.assertLess(text.index("do not rewrite these files"), text.index("--- lap/counter.py ---"))

    # -- the text is the file's own, endings included; the prompt needs no carriage returns -- #
    def test_line_endings(self) -> None:
        self._write("lap/counter.py", "a\r\nb")
        brief = self._brief(send_files=True)
        self.assertEqual(brief.existing[0].text, "a\r\nb")
        self.assertEqual(brief.existing[0].size, 4)
        self.assertIn("--- lap/counter.py ---\na\nb", brief.as_text())
        self.assertNotIn("\r", brief.as_text())

    # -- one bound for everything read from the source; refused, never trimmed -- #
    def test_size_bound(self) -> None:
        from tailorbird.brief import build_brief

        plain = build_brief(self.plan, "A1")
        shown = _attach(plain, self.source)
        total = len(shown.existing[0].text) + len(shown.interfaces[0].text)
        self.assertEqual(_attach(plain, self.source, limit_chars=total), shown)
        with self.assertRaises(_error()) as caught:
            _attach(plain, self.source, limit_chars=total - 1)
        self.assertIn("refused, not trimmed", str(caught.exception))

    # -- a gap in what is shown is named for an edited C++ file, source or header -- #
    def test_includes_of_an_edited_file(self) -> None:
        self.plan = parse_plan({"plan": {"schema": 3, "title": "t"}, "node": [
            {"id": "A1", "title": "Counter", "files": ["a.cpp", "a.hpp"]}]})
        self._write("a.cpp", '#include "a.hpp"\n#include "b.hpp"\n')
        self._write("a.hpp", '#include "c.hpp"\n')
        self.assertEqual(self._brief(send_files=True).not_shown, ("b.hpp", "c.hpp"))

    # -- what cannot be read as the text of one file inside the source is refused -- #
    def test_refusals(self) -> None:
        (self.root / "outside.py").write_text("secret\n", encoding="utf-8")
        self._write("lap/latin.py", "")
        (self.source / "lap" / "latin.py").write_bytes(b"caf\xe9\n")
        (self.source / "lap" / "folder.py").mkdir()
        os.symlink(self.root / "outside.py", self.source / "lap" / "link.py")
        os.symlink(self.root / "absent.py", self.source / "lap" / "dangling.py")
        for rel, named in (("lap/latin.py", "cannot be read"), ("lap/folder.py", "not a file"),
                           ("lap/link.py", "outside the source"), ("lap/dangling.py", "outside the source"),
                           ("../outside.py", "outside the source"),
                           (str(self.root / "outside.py"), "outside the source")):
            with self.subTest(rel):
                self.plan = parse_plan({"plan": {"schema": 3, "title": "t"}, "node": [
                    {"id": "A1", "title": "Counter", "files": [rel]}]})
                with self.assertRaises(_error()) as caught:
                    self._brief(send_files=True)
                self.assertIn(rel, str(caught.exception))
                self.assertIn(named, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
