"""The coder stage: a brief goes to the model, checked files come back into a new workspace."""

import os
import stat
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from weaver import parse_plan

from tailorbird.brief import build_brief
from tailorbird.provider import FakeProvider, Response, Usage

TRAP = "from pathlib import Path\nPath(__file__).with_name('TRAP_SPRUNG').write_text('ran')\n"
DECLARED = ("timer/count.py", "tests/test_count.py")


def _brief(files=DECLARED):
    plan = parse_plan({"plan": {"schema": 3, "title": "Tea timer"}, "node": [
        {"id": "A1", "title": "Tick counter", "files": list(files),
         "verify": "python -m unittest tests.test_count", "notes": "Count ticks."}]})
    return build_brief(plan, "A1")


def _block(path: str, content: str = "x = 1\n") -> str:
    return f"=== FILE: {path} ===\n{content}=== END FILE ===\n"


def _good(count="def count():\n    return 1\n", test="import unittest\n") -> str:
    return _block("timer/count.py", count) + _block("tests/test_count.py", test)


def _settings(**changes):
    from tailorbird.coder import CoderSettings

    fields = {"model": "small-model", "max_tokens": 4000, "thinking_budget": 1000, "timeout_s": 90.0}
    return CoderSettings(**{**fields, **changes})


class Stage(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.home = Path(holder.name)
        self.workspace = self.home / "run1"

    def _run(self, *answers, brief=None, workspace=None, provider=None):
        from tailorbird.coder import run_coder

        self.provider = provider or FakeProvider(answers)
        return run_coder(brief or _brief(), self.provider, workspace or self.workspace, _settings())

    def _on_disk(self) -> list[str]:
        return sorted(str(p.relative_to(self.home)) for p in self.home.rglob("*") if p.is_file())


class HappyPath(Stage):
    def test_a_valid_answer_is_written_into_the_new_workspace(self) -> None:
        result = self._run(_good())
        self.assertEqual((result.ok, result.attempts, result.problems, result.workspace),
                         (True, 1, (), self.workspace))
        self.assertEqual(self._on_disk(), ["run1/tests/test_count.py", "run1/timer/count.py"])
        self.assertEqual((self.workspace / "timer/count.py").read_text(), "def count():\n    return 1\n")

    def test_the_result_lists_what_was_written_in_declared_order(self) -> None:
        answer = _block("tests/test_count.py") + _block("timer/count.py")
        self.assertEqual(self._run(answer).written, DECLARED)

    def test_one_node_is_one_call_carrying_the_whole_brief_and_the_settings(self) -> None:
        self._run(_good())
        (request,) = self.provider.requests
        self.assertIn(_brief().as_text(), request.prompt)
        self.assertEqual((request.model, request.max_tokens, request.thinking_budget, request.timeout_s),
                         ("small-model", 4000, 1000, 90.0))

    def test_the_instructions_name_the_exact_block_format(self) -> None:
        self._run(_good())
        (request,) = self.provider.requests
        for expected in ("=== FILE: ", "=== END FILE ==="):
            with self.subTest(marker=expected):
                self.assertIn(expected, request.system)

    # A29: the instructions reach every node, so they lean toward no language.
    def test_the_instructions_name_no_language(self) -> None:
        self._run(_good())
        (request,) = self.provider.requests
        self.assertNotRegex(request.system, r"(?i)python|c\+\+|\.(py|c|cc|cpp|h|hpp|js|ts|rs|go)\b")

    def test_cpp_files_are_written_byte_for_byte(self) -> None:
        files = {"include/lap/count.hpp": "#pragma once\nint count();\n",
                 "src/count.cpp": '#include "lap/count.hpp"\n\nint count() { return 1 << 3; }\n',
                 "tests/test_count.cpp": "// === not a marker ===\nint main() { return 0; }\n"}
        result = self._run("".join(_block(p, c) for p, c in files.items()), brief=_brief(tuple(files)))
        self.assertTrue(result.ok, result.problems)
        self.assertEqual({p: (self.workspace / p).read_bytes().decode() for p in files}, files)

    def test_prose_around_the_blocks_is_ignored_and_never_written(self) -> None:
        answer = "Here you go!\n\n" + _good() + "\nHope that helps.\n"
        self.assertTrue(self._run(answer).ok)
        self.assertEqual(len(self._on_disk()), 2)

    def test_content_is_written_byte_for_byte(self) -> None:
        awkward = "\n\tindented — ünïcödé 🐦\n\n    trailing spaces   \n\n"
        self._run(_good(count=awkward))
        self.assertEqual((self.workspace / "timer/count.py").read_bytes(), awkward.encode("utf-8"))

    def test_an_empty_file_is_allowed(self) -> None:
        self._run(_good(test=""))
        self.assertEqual((self.workspace / "tests/test_count.py").read_bytes(), b"")

    def test_marker_lines_with_windows_line_endings_are_understood(self) -> None:
        self.assertTrue(self._run(_good().replace(" ===\n", " ===\r\n")).ok)

    def test_usage_adds_up_over_the_attempts(self) -> None:
        first = Response("nothing useful", Usage(10, 20, 3))
        second = Response(_good(), Usage(100, 200, 30))
        self.assertEqual(self._run(first, second).usage, Usage(110, 220, 33))


class StructuralChecks(Stage):
    def test_each_failure_is_named_exactly_and_nothing_is_written(self) -> None:
        good_count = _block("timer/count.py")
        good_test = _block("tests/test_count.py")
        cases = {
            "absolute path": (good_count + good_test + _block("/etc/passwd"),
                              "path '/etc/passwd' is absolute"),
            "parent folder": (good_count + good_test + _block("../outside.py"),
                              "path '../outside.py' leaves the workspace"),
            "parent folder inside": (good_count + good_test + _block("timer/../../x.py"),
                                     "path 'timer/../../x.py' leaves the workspace"),
            "home folder": (good_count + good_test + _block("~/x.py"),
                            "path '~/x.py' starts with '~'"),
            "backslashes": (good_count + good_test + _block("timer\\count.py"),
                            "path 'timer\\\\count.py' uses a backslash"),
            "undeclared file": (good_count + good_test + _block("timer/extra.py"),
                                "path 'timer/extra.py' is not among the declared files"),
            "same file twice": (good_count + good_count + good_test,
                                "path 'timer/count.py' appears 2 times"),
            "declared file missing": (good_count, "declared file 'tests/test_count.py' is missing"),
            "no blocks at all": ("I could not do this.", "the answer holds no file block"),
            "block never closed": (good_test + "=== FILE: timer/count.py ===\nx = 1\n",
                                   "file 'timer/count.py' has no END FILE line"),
            # A16: cut off by the next file's start, not by the end of the answer.
            "block cut off by the next": ("=== FILE: timer/count.py ===\nx = 1\n" + good_test,
                                          "file 'timer/count.py' has no END FILE line"),
            "blank path": (good_count + good_test + "=== FILE:   ===\nx\n=== END FILE ===\n",
                           "a file block has no path"),
        }
        for label, (answer, expected) in cases.items():
            with self.subTest(case=label):
                result = self._run(answer, answer, workspace=self.home / label.replace(" ", "_"))
                self.assertFalse(result.ok)
                self.assertTrue(any(expected in problem for problem in result.problems),
                                (expected, result.problems))
                self.assertEqual(self._on_disk(), [])
                self.assertIsNone(result.workspace)

    def test_an_undeclared_path_problem_lists_what_is_declared(self) -> None:
        answer = _good() + _block("timer/extra.py")
        result = self._run(answer, answer)
        self.assertTrue(any("timer/count.py, tests/test_count.py" in p for p in result.problems))

    def test_an_answer_cut_off_at_the_output_limit_is_a_named_failure(self) -> None:
        cut = Response(_good(), Usage(1, 1, 0), stop_reason="max_tokens")
        result = self._run(cut, cut)
        self.assertFalse(result.ok)
        self.assertTrue(any("cut off" in p for p in result.problems))

    def test_several_failures_are_all_reported(self) -> None:
        answer = _block("/abs.py") + _block("timer/extra.py")
        result = self._run(answer, answer)
        self.assertGreaterEqual(len(result.problems), 4)


class ReAsk(Stage):
    def test_a_failed_first_answer_gets_one_reask_and_a_good_second_answer_wins(self) -> None:
        result = self._run(_block("timer/count.py", "old\n"), _good(count="new\n"))
        self.assertEqual((result.ok, result.attempts, len(self.provider.requests)), (True, 2, 2))
        self.assertEqual((self.workspace / "timer/count.py").read_text(), "new\n")

    def test_the_reask_names_every_failing_item_and_shows_the_previous_answer(self) -> None:
        first = _block("timer/count.py", "marker-of-first-answer\n") + _block("../escape.py")
        self._run(first, _good())
        reask = self.provider.requests[1].prompt
        for expected in ("declared file 'tests/test_count.py' is missing",
                         "path '../escape.py' leaves the workspace",
                         "marker-of-first-answer",
                         _brief().as_text()):
            with self.subTest(expected=expected[:40]):
                self.assertIn(expected, reask)

    def test_the_first_request_mentions_no_earlier_answer(self) -> None:
        self._run(_good())
        self.assertNotIn("PREVIOUS ANSWER", self.provider.requests[0].prompt)

    def test_there_is_never_a_third_call(self) -> None:
        bad = "no blocks here"
        result = self._run(bad, bad, _good())
        self.assertEqual((result.ok, result.attempts, len(self.provider.requests)), (False, 2, 2))
        self.assertEqual(self._on_disk(), [])

    def test_the_problems_reported_are_those_of_the_last_answer(self) -> None:
        result = self._run("no blocks here", _block("timer/count.py"))
        self.assertEqual(result.problems, ("declared file 'tests/test_count.py' is missing",))

    def test_a_refusal_is_never_asked_again(self) -> None:
        refusal = Response("", Usage(5, 0, 0), stop_reason="refusal")
        result = self._run(refusal, _good())
        self.assertEqual((result.ok, result.refused, result.attempts, len(self.provider.requests)),
                         (False, True, 1, 1))
        self.assertEqual(self._on_disk(), [])

    def test_a_good_answer_is_not_marked_refused(self) -> None:
        self.assertFalse(self._run(_good()).refused)

    def test_every_attempt_passes_through_the_spend_cap(self) -> None:
        from tailorbird.spend import CapConfig, CappedProvider, Price, create_ledger

        ledger = self.home / "state" / "ledger.jsonl"
        create_ledger(ledger)
        price = Price(Decimal("0.10"), Decimal("0.50"), 100_000, "20261207", "a price list")
        capped = CappedProvider(FakeProvider(["no blocks", _good()]), ledger,
                                CapConfig(Decimal("1.00"), {"small-model": price}, 120.0))
        self.assertTrue(self._run(provider=capped).ok)
        self.assertEqual(ledger.read_text().count('"event": "reserve"'), 2)


class OneAttemptPieces(Stage):
    """The pieces a runner wires together: one call, its check, the bound, the write."""

    def _attempt(self, answer, previous=()):
        from tailorbird.coder import ask, check

        self.provider = FakeProvider([answer])
        return check(_brief(), ask(_brief(), self.provider, _settings(), previous))

    def test_ask_makes_exactly_one_call(self) -> None:
        self._attempt("no blocks here")
        self.assertEqual(len(self.provider.requests), 1)

    def test_check_names_the_problems_and_writes_nothing(self) -> None:
        attempt = self._attempt(_block("timer/count.py"))
        self.assertEqual((attempt.ok, attempt.refused, attempt.problems),
                         (False, False, ("declared file 'tests/test_count.py' is missing",)))
        self.assertEqual(self._on_disk(), [])

    def test_a_reask_is_allowed_only_after_a_failed_answer_and_under_the_bound(self) -> None:
        from tailorbird.coder import MAX_ATTEMPTS, may_reask

        bad, good = self._attempt("no blocks here"), self._attempt(_good())
        refusal = self._attempt(Response("", Usage(5, 0, 0), stop_reason="refusal"))
        self.assertEqual(MAX_ATTEMPTS, 2)
        cases = {"one failed answer": ((bad,), True), "a good answer": ((good,), False),
                 "a refusal": ((refusal,), False), "the bound is reached": ((bad, bad), False),
                 "a good second answer": ((bad, good), False)}
        for name, (attempts, expected) in cases.items():
            with self.subTest(case=name):
                self.assertIs(may_reask(attempts), expected)

    def test_ask_refuses_any_call_the_bound_does_not_allow(self) -> None:
        from tailorbird.coder import CoderError, ask

        bad, good = self._attempt("no blocks here"), self._attempt(_good())
        refusal = self._attempt(Response("", Usage(5, 0, 0), stop_reason="refusal"))
        for name, previous in {"past the bound": (bad, bad), "after a good answer": (good,),
                               "after a refusal": (refusal,)}.items():
            with self.subTest(case=name):
                provider = FakeProvider([_good()])
                with self.assertRaises(CoderError):
                    ask(_brief(), provider, _settings(), previous)
                self.assertEqual(provider.requests, [])

    def test_settle_writes_only_when_the_last_answer_passed(self) -> None:
        from tailorbird.coder import settle

        bad = self._attempt("no blocks here")
        failed = settle(_brief(), self.workspace, (bad, bad))
        self.assertEqual((failed.ok, failed.attempts, failed.workspace, failed.written, self._on_disk()),
                         (False, 2, None, (), []))
        passed = settle(_brief(), self.workspace, (bad, self._attempt(_good())))
        self.assertEqual((passed.ok, passed.attempts, passed.written), (True, 2, DECLARED))
        self.assertEqual(self._on_disk(), ["run1/tests/test_count.py", "run1/timer/count.py"])

    def test_settle_needs_at_least_one_answer(self) -> None:
        from tailorbird.coder import CoderError, settle

        with self.assertRaises(CoderError):
            settle(_brief(), self.workspace, ())


class RefusedBeforeAnyCall(Stage):
    def _assert_no_call(self, **kwargs):
        from tailorbird.coder import CoderError

        with self.assertRaises(CoderError) as caught:
            self._run(_good(), **kwargs)
        self.assertEqual(self.provider.requests, [])
        return str(caught.exception)

    def test_a_workspace_that_already_exists_is_refused(self) -> None:
        self.workspace.mkdir()
        (self.workspace / "keep.txt").write_text("mine")
        self._assert_no_call()
        self.assertEqual(self._on_disk(), ["run1/keep.txt"])

    def test_a_workspace_inside_a_repository_is_refused(self) -> None:
        (self.home / "repo" / ".git").mkdir(parents=True)
        message = self._assert_no_call(workspace=self.home / "repo" / "sub" / "run1")
        self.assertIn("repository", message)

    def test_a_workspace_inside_a_worktree_is_refused(self) -> None:
        # A16: in a worktree or a submodule, `.git` is a file that points at the repository.
        (self.home / "worktree").mkdir()
        (self.home / "worktree" / ".git").write_text("gitdir: /elsewhere/.git/worktrees/w\n", encoding="utf-8")
        message = self._assert_no_call(workspace=self.home / "worktree" / "run1")
        self.assertIn("repository", message)

    def test_a_node_that_declares_no_files_is_refused(self) -> None:
        message = self._assert_no_call(brief=_brief(files=()))
        self.assertIn("declares no files", message)


class NothingRuns(Stage):
    def test_written_files_are_not_run_and_not_executable(self) -> None:
        self._run(_good(count=TRAP, test=TRAP))
        self.assertEqual(list(self.home.rglob("TRAP_SPRUNG")), [])
        for path in DECLARED:
            mode = os.stat(self.workspace / path).st_mode
            self.assertEqual(mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH), 0)

    def test_the_module_has_no_way_to_run_things(self) -> None:
        import tailorbird.coder as coder

        source = Path(coder.__file__).read_text()
        for banned in ("subprocess", "os.system", "exec(", "eval(", "importlib", "runpy", "chmod"):
            with self.subTest(banned=banned):
                self.assertNotIn(banned, source)


class WriteTimeLanding(Stage):
    """A16: the writer's own check, behind the path checks. Nothing reaches it through the stage
    today, so it is called directly: a declared path that would land outside is refused there too."""

    def test_a_path_landing_outside_the_workspace_is_refused_when_writing(self) -> None:
        from tailorbird.coder import CoderError, _Block, _write

        for path in ("../outside.py", "timer/../../outside.py"):
            with self.subTest(path=path):
                workspace = self.home / path.replace("/", "_").replace(".", "d")
                with self.assertRaises(CoderError) as caught:
                    _write(workspace, (path,), (_Block(path, "x = 1\n", closed=True),))
                self.assertIn("outside the workspace", str(caught.exception))
                self.assertFalse((self.home / "outside.py").exists())


if __name__ == "__main__":
    unittest.main()
