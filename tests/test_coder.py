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


def _question(spec="Count ticks.", readings=("from zero", "from one"), taken="from zero",
              files="timer/count.py") -> str:
    listed = "".join(f"- {reading}\n" for reading in readings)
    return (f"=== QUESTION ===\nSPEC: {spec}\nREADINGS:\n{listed}TAKEN: {taken}\nFILES: {files}\n"
            f"=== END QUESTION ===\n")


class Questions(Stage):
    """A30: an answer may hold up to three questions beside its files. Such an answer is an ask."""

    def _check(self, answer, brief=None):
        from tailorbird.coder import check

        return check(brief or _brief(), answer if isinstance(answer, Response)
                     else Response(answer, Usage(1, 1, 0)))

    def test_one_to_three_questions_make_the_answer_an_ask(self) -> None:
        for count in (1, 2, 3):
            for label, files in (("with files", _good()), ("with some files", _block("timer/count.py")),
                                 ("with no file", "")):
                with self.subTest(questions=count, case=label):
                    attempt = self._check(files + _question() * count)
                    self.assertEqual((attempt.problems, attempt.asked, len(attempt.questions)), ((), True, count))

    def test_an_answer_without_questions_is_not_an_ask(self) -> None:
        attempt = self._check(_good())
        self.assertEqual((attempt.ok, attempt.asked, attempt.questions), (True, False, ()))

    def test_the_four_parts_are_read(self) -> None:
        (question,) = self._check(_good() + _question(files="timer/count.py, tests/test_count.py")).questions
        self.assertEqual((question.spec, question.readings, question.taken, question.files),
                         ("Count ticks.", ("from zero", "from one"), "from zero", DECLARED))

    def test_parts_may_run_over_several_lines(self) -> None:
        text = ("=== QUESTION ===\r\nSPEC: Count\n  ticks.\nREADINGS:\n- from zero,\n  as arrays do\n- from one\n"
                "TAKEN:\nfrom zero\nFILES:\n- timer/count.py\n- `tests/test_count.py`\n=== END QUESTION ===\r\n")
        (question,) = self._check(text).questions
        self.assertEqual((question.spec, question.readings, question.taken, question.files),
                         ("Count ticks.", ("from zero, as arrays do", "from one"), "from zero", DECLARED))

    def test_questions_and_files_may_come_in_any_order(self) -> None:
        attempt = self._check(_question() + _block("timer/count.py", "a\n") + _question() + _block("tests/test_count.py"))
        self.assertEqual((attempt.problems, len(attempt.questions), attempt.blocks[0].content), ((), 2, "a\n"))

    def test_a_malformed_question_is_a_failed_check_that_names_it(self) -> None:
        whole = _question()
        cases = {
            "no spec line": (whole.replace("SPEC: Count ticks.\n", ""), "question 2 has no SPEC"),
            "blank spec line": (whole.replace("Count ticks.", "  "), "question 2 has no SPEC"),
            "no readings": (_question(readings=()), "question 2 has no READINGS"),
            "one reading": (_question(readings=("from zero",)), "question 2 gives only one reading"),
            "an empty first reading": (_question(readings=("", "from zero")), "question 2 gives only one reading"),
            "nothing taken": (_question(taken=""), "question 2 has no TAKEN"),
            "no files": (_question(files=""), "question 2 has no FILES"),
            "a file not declared": (_question(files="timer/other.py"),
                                    "question 2 names 'timer/other.py', which is not among the declared files"),
            "a part twice": (whole.replace("TAKEN:", "TAKEN: from one\nTAKEN:"), "question 2 gives TAKEN twice"),
            "never closed": (whole.replace("=== END QUESTION ===\n", ""), "question 2 has no END QUESTION line"),
            "cut off by a file": (whole.replace("=== END QUESTION ===\n", "") + _good(),
                                  "question 2 has no END QUESTION line"),
            "closed as a file": (whole.replace("END QUESTION", "END FILE"), "question 2 has no END QUESTION line"),
        }
        for label, (bad, expected) in cases.items():
            with self.subTest(case=label):
                attempt = self._check(_question() + bad)
                self.assertEqual((attempt.ok, attempt.asked), (False, False))
                self.assertEqual(len(attempt.problems), 1, attempt.problems)
                self.assertIn(expected, attempt.problems[0])

    def test_a_fourth_question_is_a_failed_check(self) -> None:
        attempt = self._check(_good() + _question() * 4)
        self.assertEqual((attempt.asked, attempt.problems),
                         (False, ("the answer holds 4 questions; at most 3 are allowed",)))

    def test_the_file_checks_still_hold_in_an_ask(self) -> None:
        cases = {"undeclared": (_block("timer/extra.py"), "path 'timer/extra.py' is not among the declared files"),
                 "outside": (_block("../x.py"), "path '../x.py' leaves the workspace"),
                 "twice": (_block("timer/count.py") * 2, "path 'timer/count.py' appears 2 times"),
                 "not closed": ("=== FILE: timer/count.py ===\nx\n", "file 'timer/count.py' has no END FILE line")}
        for label, (files, expected) in cases.items():
            with self.subTest(case=label):
                attempt = self._check(files + _question())
                self.assertFalse(attempt.asked)
                self.assertTrue(any(expected in problem for problem in attempt.problems), attempt.problems)

    def test_an_ask_cut_off_at_the_output_limit_is_a_failure(self) -> None:
        attempt = self._check(Response(_question(), Usage(1, 1, 0), stop_reason="max_tokens"))
        self.assertFalse(attempt.asked)
        self.assertTrue(any("cut off" in problem for problem in attempt.problems))

    def test_a_question_inside_a_file_never_ends_up_as_file_content(self) -> None:
        for label, inside in (("a whole question", _question()), ("only its end", "=== END QUESTION ===\n"),
                              ("only its start", "=== QUESTION ===\n")):
            with self.subTest(case=label):
                attempt = self._check(f"=== FILE: timer/count.py ===\nx = 1\n{inside}=== END FILE ===\n"
                                      + _block("tests/test_count.py"))
                self.assertIn("file 'timer/count.py' has no END FILE line", attempt.problems)

    def test_a_missing_file_is_still_a_failure_without_a_question(self) -> None:
        self.assertEqual(self._check(_block("timer/count.py")).problems,
                         ("declared file 'tests/test_count.py' is missing",))

    def test_an_ask_is_never_asked_again_and_never_lands_in_the_workspace(self) -> None:
        for label, files in (("whole attempt", _good()), ("part of one", _block("timer/count.py")), ("none", "")):
            with self.subTest(case=label):
                workspace = self.home / label / "workspace"
                result = self._run(files + _question(), _good(), workspace=workspace)
                self.assertEqual((len(self.provider.requests), result.attempts), (1, 1))
                self.assertEqual((result.ok, result.asked, result.refused, result.problems, result.workspace,
                                  result.written), (False, True, False, (), None, ()))
                self.assertEqual(len(result.questions), 1)
                self.assertFalse(workspace.exists())

    def test_the_attempt_lands_beside_the_workspace_under_its_own_name(self) -> None:
        cases = {"whole": (_good(count="guess\n"), DECLARED), "part": (_block("timer/count.py", "guess\n"), DECLARED[:1])}
        for label, (files, attempted) in cases.items():
            with self.subTest(case=label):
                run = self.home / label
                result = self._run(files + _question(), workspace=run / "workspace")
                self.assertEqual((result.attempt, result.attempted), (run / "attempt", attempted))
                self.assertEqual((run / "attempt" / "timer/count.py").read_text(), "guess\n")
                self.assertEqual(sorted(str(p.relative_to(run)) for p in run.rglob("*") if p.is_file()),
                                 sorted(f"attempt/{path}" for path in attempted))

    def test_an_ask_without_files_leaves_no_attempt_folder(self) -> None:
        result = self._run(_question())
        self.assertEqual((result.attempt, result.attempted, list(self.home.iterdir())), (None, (), []))

    def test_a_draft_has_no_attempt(self) -> None:
        result = self._run(_good())
        self.assertEqual((result.attempt, result.attempted), (None, ()))

    def test_a_malformed_question_gets_the_one_reask(self) -> None:
        result = self._run(_question(taken=""), _good() + _question())
        self.assertEqual((result.asked, result.attempts), (True, 2))
        self.assertIn("question 1 has no TAKEN", self.provider.requests[1].prompt)

    def test_a_reask_keeps_the_questions_only_if_there_were_any(self) -> None:
        # Told only to fix its files, a model could drop the question and hand in the guess as a draft.
        for label, first, expected in (("asked", _question(taken=""), "every file and every question in full"),
                                       ("did not", "no blocks", "every file in full")):
            with self.subTest(case=label):
                self._run(first, _good(), workspace=self.home / label)
                self.assertIn(f"Answer again with {expected}", self.provider.requests[1].prompt)

    def test_a_draft_and_a_failure_report_no_question(self) -> None:
        for label, answers in (("draft", (_good(),)), ("failure", (_question(taken=""),) * 2)):
            with self.subTest(case=label):
                result = self._run(*answers, workspace=self.home / label)
                self.assertEqual((result.asked, result.questions), (False, ()))

    def test_the_instructions_say_how_to_ask_when_to_and_when_not_to(self) -> None:
        self._run(_good())
        system = self.provider.requests[0].system
        for expected in ("=== QUESTION ===", "=== END QUESTION ===", "SPEC:", "READINGS:", "TAKEN:", "FILES:",
                         "at most 3 questions", "different behaviour", "already says", "best attempt"):
            with self.subTest(expected=expected):
                self.assertIn(expected, system)


def _edit(path="timer/count.py", find="    return 1\n", replace="    return 2\n") -> str:
    return f"=== EDIT: {path} ===\n=== FIND ===\n{find}=== REPLACE ===\n{replace}=== END EDIT ===\n"


class Edits(Stage):
    """A36: a file that exists takes edit blocks and comes back finished; a new one takes a file block."""

    OLD = "def count():\r\n    return 1"  # its own line endings, and no newline at the end

    def _edit_brief(self, **existing):
        from dataclasses import replace

        from tailorbird.brief import Existing

        files = existing or {"timer/count.py": self.OLD}
        return replace(_brief(), existing=tuple(Existing(path, text) for path, text in files.items()))

    def _check(self, answer, brief=None):
        from tailorbird.coder import check

        return check(brief or self._edit_brief(), Response(answer, Usage(1, 1, 0)))

    def test_the_finished_files_are_written(self) -> None:
        result = self._run(_edit() + _block("tests/test_count.py"), brief=self._edit_brief())
        self.assertEqual((result.ok, result.problems, result.written), (True, (), DECLARED))
        self.assertEqual((self.workspace / "timer/count.py").read_bytes(), b"def count():\r\n    return 2")
        self.assertEqual((self.workspace / "tests/test_count.py").read_text(), "x = 1\n")

    def test_edits_of_one_file_apply_in_order_wherever_they_stand(self) -> None:
        answer = (_edit(replace="    return 5\n") + _block("tests/test_count.py")
                  + _edit(find="    return 5\n", replace="    return 6\n"))
        self._run(answer, brief=self._edit_brief())
        self.assertEqual((self.workspace / "timer/count.py").read_bytes(), b"def count():\r\n    return 6")

    def test_the_wrong_kind_of_block_is_a_named_problem(self) -> None:
        new = _block("tests/test_count.py")
        blank = self._edit_brief(**{"timer/count.py": "\n"})
        rows = {
            "a whole file for one that exists": (_block("timer/count.py") + new, None,
                                                 "'timer/count.py' exists already"),
            "an edit of a new file": (_edit() + _edit("tests/test_count.py"), None,
                                      "nothing to edit in 'tests/test_count.py'"),
            "an edit of a file that is empty": (_edit() + new, blank, "nothing to edit in 'timer/count.py'"),
            "both kinds for one file": (_edit() + _block("timer/count.py") + new, None,
                                        "'timer/count.py' exists already"),
            "an edit in a run that changes nothing": (_good() + _edit(), _brief(), "nothing to edit in"),
        }
        for name, (answer, brief, expected) in rows.items():
            with self.subTest(name):
                (problem,) = self._check(answer, brief).problems
                self.assertIn(expected, problem)

    def test_an_empty_file_that_exists_is_written_whole(self) -> None:
        self.assertEqual(self._check(_good(), self._edit_brief(**{"timer/count.py": ""})).problems, ())

    def test_what_is_wrong_with_an_edit_is_named(self) -> None:
        new = _block("tests/test_count.py")
        for name, answer, expected in (
                ("no match", _edit(find="nope\n") + new, "edit 1 of 'timer/count.py' matches 0 times"),
                ("never closed", new + _edit().replace("=== END EDIT ===\n", ""), "has no END EDIT line"),
                ("cut off by a file", _edit().replace("=== END EDIT ===\n", "") + new, "has no END EDIT line"),
                ("undeclared", _edit() + _edit("other.py") + new, "'other.py' is not among the declared files"),
                ("leaves the workspace", _edit() + _edit("../x.py") + new, "'../x.py' leaves the workspace"),
                ("no path", _edit() + _edit("") + new, "an edit block has no path"),
                ("no EDIT line", _edit() + _edit().split("\n", 1)[1] + new, "outside an edit block"),
                ("existing file left out", new, "declared file 'timer/count.py' is missing"),
                ("new file left out", _edit(), "declared file 'tests/test_count.py' is missing")):
            with self.subTest(name):
                (problem,) = self._check(answer).problems
                self.assertIn(expected, problem)

    def test_an_edit_inside_a_file_never_ends_up_as_file_content(self) -> None:
        for inside in (_edit(), "=== EDIT: timer/count.py ===\n", "=== FIND ===\n", "=== REPLACE ===\n",
                       "=== END EDIT ===\n"):
            with self.subTest(inside=inside[:20]):
                answer = _edit() + _block("tests/test_count.py", f"x = 1\n{inside}")
                self.assertIn("file 'tests/test_count.py' has no END FILE line", self._check(answer).problems)

    def test_a_failed_edit_is_asked_again_once_against_the_files_as_shown(self) -> None:
        bad, good = _edit(find="nope\n") + _block("tests/test_count.py"), _edit() + _block("tests/test_count.py")
        result = self._run(bad, good, brief=self._edit_brief())
        self.assertEqual((result.ok, result.attempts), (True, 2))
        prompt = self.provider.requests[1].prompt
        self.assertIn("edit 1 of 'timer/count.py' matches 0 times", prompt)
        self.assertIn("Answer again with every edit and every file in full", prompt)
        self.assertIn("None of your edits was applied", prompt)
        result = self._run(bad, bad, brief=self._edit_brief(), workspace=self.home / "run2")
        self.assertEqual((result.ok, result.attempts, (self.home / "run2").exists()), (False, 2, False))

    def test_the_reask_of_a_plain_draft_speaks_of_no_edit(self) -> None:
        self._run("nothing", _good())
        self.assertNotIn("edit", self.provider.requests[1].prompt)

    def test_an_edit_run_may_ask(self) -> None:
        result = self._run(_edit() + _question(), brief=self._edit_brief())
        self.assertEqual((result.asked, result.workspace, result.attempted), (True, None, ("timer/count.py",)))
        self.assertEqual((self.home / "attempt/timer/count.py").read_bytes(), b"def count():\r\n    return 2")

    def test_a_bad_edit_beside_a_question_is_still_a_failed_check(self) -> None:
        self.assertFalse(self._check(_edit(find="nope\n") + _question()).ok)

    def test_only_an_edit_run_is_told_how_to_edit(self) -> None:
        from tailorbird.coder import SYSTEM

        self._run(_good())
        self.assertEqual(self.provider.requests[0].system, SYSTEM)
        self.assertNotIn("EDIT", SYSTEM)
        self._run(_edit() + _block("tests/test_count.py"), brief=self._edit_brief(), workspace=self.home / "run2")
        system = self.provider.requests[0].system
        self.assertTrue(system.startswith(SYSTEM))
        for expected in ("=== EDIT: path/to/file ===", "=== FIND ===", "=== REPLACE ===", "=== END EDIT ===",
                         "exactly one place"):
            with self.subTest(expected=expected):
                self.assertIn(expected, system)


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

    def test_an_earlier_attempt_beside_the_workspace_is_refused(self) -> None:
        (self.home / "attempt").mkdir()
        self.assertIn("already exists", self._assert_no_call())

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
