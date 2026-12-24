"""The manual gate: say how to verify, list what to read, and run nothing."""

import builtins
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from weaver import parse_plan

TRAP = "from pathlib import Path\nPath(__file__).with_name('TRAP_SPRUNG').write_text('ran')\n"
ASSESSED = {"scope": "L", "amount": "F", "complexity": "E"}


def _plan(*nodes: dict, overlap: list[dict] | None = None):
    data = {"plan": {"schema": 3, "title": "Tea timer"},
            "node": [{**ASSESSED, **node} for node in nodes]}
    if overlap:
        data["overlap"] = overlap
    return parse_plan(data)


def _clean_plan():
    return _plan(
        {"id": "A1", "title": "Tick counter", "verify": "python -m unittest tests.test_count"},
        {"id": "A2", "title": "Bell"},
    )


def _gate(plan, node_id, workspace):
    """The one place the tests call the unit under test."""
    from tailorbird.gate import manual_gate

    return manual_gate(plan, node_id, workspace)


class Workspace(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.home = Path(holder.name)
        self.workspace = self.home / "workspace"
        self.workspace.mkdir()

    def _write(self, relative: str, content: str = "x = 1\n") -> None:
        target = self.workspace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)


class Report(Workspace):
    def test_it_carries_the_node_the_workspace_and_the_verify_text(self) -> None:
        report = _gate(_clean_plan(), "A1", self.workspace)
        self.assertEqual((report.node_id, report.workspace, report.verify),
                         ("A1", self.workspace, "python -m unittest tests.test_count"))

    def test_files_are_listed_relative_sorted_and_at_any_depth(self) -> None:
        for relative in ("timer/count.py", "tests/test_count.py", "README.md", "timer/deep/x.py"):
            self._write(relative)
        self.assertEqual(_gate(_clean_plan(), "A1", self.workspace).files,
                         ("README.md", "tests/test_count.py", "timer/count.py", "timer/deep/x.py"))

    def test_an_empty_workspace_lists_no_files(self) -> None:
        self.assertEqual(_gate(_clean_plan(), "A1", self.workspace).files, ())

    def test_links_are_named_as_links_and_never_followed(self) -> None:
        outside = self.home / "outside"
        outside.mkdir()
        (outside / "secret.py").write_text("x")
        (self.workspace / "door").symlink_to(outside, target_is_directory=True)
        (self.workspace / "alias.py").symlink_to(outside / "secret.py")
        report = _gate(_clean_plan(), "A1", self.workspace)
        self.assertEqual(report.files, ())
        self.assertEqual(report.links, ("alias.py", "door"))


class EditedFiles(Workspace):
    """A36: the gate names each edited file and the version the edit was made against."""

    def test_the_hash_is_that_of_the_file_on_disk(self) -> None:
        from tailorbird.brief import Existing
        from tailorbird.gate import manual_gate

        self._write("a.py")
        old = "caf\u00e9\r\n"
        report = manual_gate(_clean_plan(), "A1", self.workspace, (Existing("a.py", old),))
        digest = hashlib.sha256(old.encode("utf-8")).hexdigest()
        self.assertIn(f"- a.py (sha256 {digest})", report.as_text())
        self.assertIn("changes.diff", report.as_text())
        self.assertNotIn(digest, report.as_text(local=False))  # of no use to a model

    def test_a_run_that_edited_nothing_says_nothing(self) -> None:
        self.assertNotIn("EDITED", _gate(_clean_plan(), "A1", self.workspace).as_text())


class NothingRuns(Workspace):
    def setUp(self) -> None:
        super().setUp()
        for name in ("conftest.py", "sitecustomize.py", "setup.py", "__init__.py",
                     "timer/__init__.py", "tests/test_count.py"):
            self._write(name, TRAP)

    def _sprung(self) -> list[Path]:
        return list(self.workspace.rglob("TRAP_SPRUNG"))

    def test_no_process_is_started(self) -> None:
        starters = {"subprocess.Popen": subprocess, "os.system": os, "os.popen": os,
                    "os.execv": os, "os.execve": os, "os.fork": os, "os.posix_spawn": os}
        patches = [mock.patch(target, side_effect=AssertionError(f"{target} was called"))
                   for target in starters]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        _gate(_clean_plan(), "A1", self.workspace)
        self.assertEqual(self._sprung(), [])

    def test_no_generated_file_is_imported_or_put_on_the_path(self) -> None:
        modules_before, path_before = set(sys.modules), list(sys.path)
        _gate(_clean_plan(), "A1", self.workspace)
        loaded_from_workspace = [name for name in set(sys.modules) - modules_before
                                 if str(self.workspace) in str(getattr(sys.modules[name], "__file__", ""))]
        self.assertEqual((loaded_from_workspace, sys.path, self._sprung()), ([], path_before, []))

    def test_no_generated_file_is_even_opened(self) -> None:
        real_open = builtins.open

        def guarded(file, *args, **kwargs):
            if str(self.workspace) in str(file):
                raise AssertionError(f"the gate opened {file}")
            return real_open(file, *args, **kwargs)

        with mock.patch("builtins.open", guarded), mock.patch("io.open", guarded):
            _gate(_clean_plan(), "A1", self.workspace)

    def test_the_module_does_not_even_import_a_way_to_run_things(self) -> None:
        import tailorbird.gate as gate

        source = Path(gate.__file__).read_text()
        for banned in ("subprocess", "os.system", "exec(", "eval(", "importlib", "runpy"):
            with self.subTest(banned=banned):
                self.assertNotIn(banned, source)


class PlanChecks(Workspace):
    def _checks(self, plan, node_id="A1"):
        report = _gate(plan, node_id, self.workspace)
        return report.plan_problems, report.plan_notes

    def test_a_clean_plan_has_no_problems_and_no_notes(self) -> None:
        self.assertEqual(self._checks(_clean_plan()), ((), ()))

    def test_what_fails_a_strict_build_is_a_problem(self) -> None:
        shared = {"files": ["f.py"]}
        cases = {
            "unassessed": parse_plan({"plan": {"schema": 3, "title": "t"},
                                      "node": [{"id": "A1", "title": "a"}]}),
            "overlap": _plan({"id": "A1", "title": "a", "group": "x", **shared},
                             {"id": "B1", "title": "b", "group": "y", **shared}),
            "stale acknowledgement": _plan(
                {"id": "A1", "title": "a", "group": "x", **shared},
                {"id": "B1", "title": "b", "group": "x", **shared},
                overlap=[{"file": "f.py", "nodes": ["A1", "B1"], "reason": "r"}]),
            "done on unfinished": _plan({"id": "A1", "title": "a"},
                                        {"id": "B1", "title": "b", "status": "done", "deps": ["A1"]}),
        }
        for label, plan in cases.items():
            with self.subTest(case=label):
                problems, _ = self._checks(plan)
                self.assertEqual(len(problems), 1)
                self.assertTrue(problems[0].startswith(label), problems[0])

    def test_an_acknowledged_overlap_is_a_note_not_a_problem(self) -> None:
        plan = _plan({"id": "A1", "title": "a", "group": "x", "files": ["f.py"]},
                     {"id": "B1", "title": "b", "group": "y", "files": ["f.py"]},
                     overlap=[{"file": "f.py", "nodes": ["A1", "B1"], "reason": "both append"}])
        problems, notes = self._checks(plan)
        self.assertEqual(problems, ())
        self.assertEqual(len(notes), 1)
        self.assertIn("both append", notes[0])

    def test_a_finding_that_passes_a_strict_build_is_a_note(self) -> None:
        plan = _plan({"id": "A1", "title": "a"},
                     {"id": "B1", "title": "b", "status": "done", "runtime_deps": ["A1"]})
        problems, notes = self._checks(plan)
        self.assertEqual((problems, len(notes)), ((), 1))


class AsText(Workspace):
    def test_it_says_nothing_was_run_and_gives_everything_needed_to_review(self) -> None:
        self._write("timer/count.py")
        text = _gate(_clean_plan(), "A1", self.workspace).as_text()
        for expected in ("GATE (manual) for A1: nothing in the workspace has been run.",
                         f"WORKSPACE: {self.workspace}",
                         "READ FIRST:\n- timer/count.py",
                         "THEN VERIFY: python -m unittest tests.test_count",
                         "PLAN CHECKS: clean"):
            with self.subTest(line=expected):
                self.assertIn(expected, text)

    def test_a_node_without_a_verify_check_says_so(self) -> None:
        text = _gate(_clean_plan(), "A2", self.workspace).as_text()
        self.assertIn("THEN VERIFY: (the plan names no check for A2: decide one before running anything)",
                      text)

    def test_problems_notes_links_and_an_empty_workspace_all_show(self) -> None:
        (self.workspace / "door").symlink_to(self.home, target_is_directory=True)
        plan = _plan({"id": "A1", "title": "a", "group": "x", "files": ["f.py"]},
                     {"id": "B1", "title": "b", "group": "y", "files": ["f.py"]},
                     {"id": "C1", "title": "c", "status": "done", "runtime_deps": ["A1"]})
        text = _gate(plan, "A1", self.workspace).as_text()
        for expected in ("READ FIRST:\n(the workspace holds no files)",
                         "LINKS (not followed; look before trusting):\n- door",
                         "PLAN CHECKS: 1 problem\n- overlap:",
                         "PLAN NOTES:\n- done on unfinished:"):
            with self.subTest(line=expected):
                self.assertIn(expected, text)

    def test_no_links_section_without_links(self) -> None:
        self.assertNotIn("LINKS", _gate(_clean_plan(), "A1", self.workspace).as_text())


class Refusals(Workspace):
    def test_what_cannot_be_gated_is_refused(self) -> None:
        from tailorbird.gate import GateError

        a_file = self.home / "file.txt"
        a_file.write_text("x")
        cases = {"unknown node": ("A9", self.workspace),
                 "missing workspace": ("A1", self.home / "nowhere"),
                 "workspace is a file": ("A1", a_file)}
        for label, (node_id, workspace) in cases.items():
            with self.subTest(case=label), self.assertRaises(GateError):
                _gate(_clean_plan(), node_id, workspace)


if __name__ == "__main__":
    unittest.main()
