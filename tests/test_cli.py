"""The command line: `python -m tailorbird run PLAN NODE --out DIR`.

Until a live provider exists (A5), a run needs scripted answers (`--fake`), and
every call still goes through the spend cap, on a ledger of the run's own so a
fake run can never count against the real month. `--dry-run` shows the first
prompt and the worst-case cost and asks nothing.

Exit codes: 0 a summary was written · 1 the run ended without one · 2 refused
before any model was asked · 3 failed after a model was asked · 4 the model asked.

Everything here is made up: the plan, the prices, the answers.
"""

import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from decimal import ROUND_UP, Decimal
from pathlib import Path
from unittest import mock

from weaver import load_plan

from tailorbird import coder
from tailorbird.brief import build_brief
from tailorbird.provider import FakeProvider

ROOT = Path(__file__).resolve().parent.parent
NOWHERE = "http://127.0.0.1:9"
TRACING = ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2")

PLAN = """
[plan]
schema = 3
title = "Tea timer"

[[node]]
id = "A0"
title = "Clock source"
status = "done"
scope = "L"
amount = "F"
complexity = "E"
files = ["timer/clock.py"]

[[node]]
id = "A1"
title = "Tick counter"
deps = ["A0"]
scope = "L"
amount = "F"
complexity = "E"
files = ["timer/count.py", "tests/test_count.py"]
verify = "python -m unittest tests.test_count"
notes = "Count the ticks of the made-up clock."

[[node]]
id = "V1"
title = "v0.1"
kind = "release"
deps = ["A1"]
scope = "L"
amount = "1"
complexity = "T"
verify = "tag"
"""

CONFIG = """
monthly_limit_usd = "1.00"
max_timeout_s = 120

[coder]
model = "made-up-model"
max_tokens = 4000
thinking_budget = 1000
timeout_s = 90

[summary]
model = "made-up-model"
max_tokens = 800
thinking_budget = 0
timeout_s = 60

[prices.made-up-model]
input_usd_per_mtok = "0.10"
output_usd_per_mtok = "0.50"
max_input_tokens = 100000
as_of = "20261103"
source = "a made-up price list"
"""

GOOD = ("=== FILE: timer/count.py ===\ndef count():\n    return 1\n=== END FILE ===\n"
        "=== FILE: tests/test_count.py ===\nimport unittest\n=== END FILE ===\n")
BAD = "=== FILE: timer/count.py ===\nonly one file\n=== END FILE ===\n"
ASK = ("=== QUESTION ===\nSPEC: Count the ticks.\nREADINGS:\n- from zero\n- from one\nTAKEN: from zero\n"
       "FILES: timer/count.py, tests/test_count.py\n=== END QUESTION ===\n")
PROSE = "The counter is drafted."
# A31: what surrounds A1 when it asks: a dependent over each seam, one further on, and a lane of its own.
AROUND = "".join(f'\n[[node]]\nid = "{n}"\ntitle = "{t}"\nstatus = "{s}"\n{d}\nscope = "L"\namount = "1"\n'
                 f'complexity = "T"\n' for n, t, s, d in (
                     ("B1", "Shows the count", "todo", 'deps = ["A1"]'),
                     ("B2", "Reads the count", "doing", 'runtime_deps = ["A1"]'),
                     ("B3", "Sums it up", "todo", 'deps = ["B2"]'),
                     ("C1", "Paint the lid", "todo", ""),
                     ("C2", "Buy the tea", "done", "")))
# A13: the made-up word on the boundary list, and the list itself (its pattern sits on line 2).
WORD = "plumtree"
PATTERNS = "# made-up list\nplum ?tree\n"


def _usd(value: Decimal) -> str:
    return f"${value.quantize(Decimal('0.000001'), rounding=ROUND_UP)}"


class Cli(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.home = Path(holder.name)
        self.plan = self.home / "plan.toml"
        self.plan.write_text(PLAN, encoding="utf-8")
        self.config = self.home / "config.toml"
        self.config.write_text(CONFIG, encoding="utf-8")
        self.patterns = self.home / "patterns.txt"
        self.patterns.write_text(PATTERNS, encoding="utf-8")
        self.out = self.home / "out"
        # AMBIENT: the environment inherited from the caller. Defence: tracing variables stripped, endpoint
        # at a closed local port. In-process only, so no case here switches tracing on: the client caches
        # what it read, and such a case could not fail. Those cases live in AsAProgram.
        # AMBIENT: the home folder, where the default config lives. Defence: HOME points at an empty folder
        # inside the test's own, so a real ~/.config/tailorbird/config.toml is never read. Path.home() reads
        # HOME on every call, so nothing is cached.
        environment ={name: value for name, value in os.environ.items() if name not in TRACING}
        environment["LANGSMITH_ENDPOINT"] = NOWHERE
        self.user_home = self.home / "user_home"
        self.user_home.mkdir()
        environment["HOME"] = str(self.user_home)
        patcher = mock.patch.dict(os.environ, environment, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.asked = []
        real = FakeProvider.complete

        def counted(fake, request):
            self.asked.append(request)
            return real(fake, request)

        patcher = mock.patch.object(FakeProvider, "complete", counted)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _answers(self, *answers) -> Path:
        path = self.home / "answers.json"
        path.write_text(json.dumps(list(answers)), encoding="utf-8")
        return path

    def _main(self, *extra, node="A1", out=None, config=True, patterns=True):
        """Run the command line in this process; returns (exit code, stdout, stderr)."""
        from tailorbird.__main__ import main

        argv = ["run", str(self.plan), node, "--out", str(out or self.out)]
        argv += ["--config", str(self.config)] if config else []
        argv += ["--patterns", str(self.patterns)] if patterns else []
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = main([*argv, *extra])
            except SystemExit as exit_:
                code = exit_.code
        return code, stdout.getvalue(), stderr.getvalue()

    def _fake(self, answers, *extra, **kwargs):
        return self._main("--fake", str(self._answers(*answers)), *extra, **kwargs)


class FakeRun(Cli):
    """A whole run on scripted answers leaves the workspace, the gate, the summary and the ledger."""

    def setUp(self) -> None:
        super().setUp()
        self.code, self.stdout, self.stderr = self._fake((GOOD, PROSE))

    # -- exit 0 means a summary was written -- #
    def test_exit_zero(self) -> None:
        self.assertEqual(self.code, 0, self.stderr)

    # -- the coder's files land in the workspace, inside DIR -- #
    def test_workspace(self) -> None:
        self.assertEqual((self.out / "workspace" / "timer" / "count.py").read_text(encoding="utf-8"),
                         "def count():\n    return 1\n")

    # -- the gate's report is written: nothing has been run, read first -- #
    def test_gate_report(self) -> None:
        gate = (self.out / "gate.txt").read_text(encoding="utf-8")
        self.assertIn("nothing in the workspace has been run", gate)
        self.assertIn("timer/count.py", gate)

    # -- the summary carries the prose and the computed facts -- #
    def test_summary(self) -> None:
        summary = (self.out / "summary.txt").read_text(encoding="utf-8")
        self.assertIn(PROSE, summary)
        self.assertIn("FACTS (computed from the plan", summary)

    # -- every call went through the cap: one reservation and one settlement per call -- #
    def test_ledger_counts_each_call(self) -> None:
        lines = (self.out / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        events = [json.loads(line)["event"] for line in lines]
        self.assertEqual(sorted(events), ["reserve", "reserve", "settle", "settle"])
        self.assertEqual(len(self.asked), 2)

    # -- the reader is pointed at the gate before anything else -- #
    def test_points_at_the_gate(self) -> None:
        self.assertIn(str(self.out / "gate.txt"), self.stdout)
        self.assertIn("plain", self.stdout)

    # -- the real ledger is never named: a fake run has its own -- #
    def test_real_ledger_untouched(self) -> None:
        self.assertNotIn(".local/state/tailorbird", self.stdout + self.stderr)


class Outcomes(Cli):
    # -- a re-ask that succeeds is still a full run -- #
    def test_one_reask(self) -> None:
        code, _, stderr = self._fake((BAD, GOOD, PROSE))
        self.assertEqual(code, 0, stderr)
        self.assertEqual(len(self.asked), 3)

    # -- two failed answers: exit 1, the problems are named, nothing is written -- #
    def test_coder_fails(self) -> None:
        code, _, stderr = self._fake((BAD, BAD))
        self.assertEqual(code, 1)
        self.assertIn("tests/test_count.py", stderr)
        self.assertFalse(self.out.exists())

    # -- a refusal: exit 1, said plainly, not asked again -- #
    def test_refusal(self) -> None:
        from tailorbird.provider import Response, Usage

        refusal = Response("", Usage(0, 0, 0), stop_reason="refusal")
        with mock.patch("tailorbird.__main__._read_answers", return_value=[refusal, GOOD, PROSE]):
            code, _, stderr = self._fake(("unused",))
        self.assertEqual(code, 1)
        self.assertIn("refused", stderr)
        self.assertEqual(len(self.asked), 1)

    # -- failing after a model was asked is exit 3, and says what was left behind -- #
    def test_fails_after_a_call(self) -> None:
        code, _, stderr = self._fake((GOOD,))  # the script runs out before the summary
        self.assertEqual(code, 3)
        self.assertIn("after 2 model call", stderr)
        self.assertIn(str(self.out / "workspace"), stderr)
        # A16: the run's own ledger is kept beside its output after a failure too, both calls on it.
        ledger = (self.out / "ledger.jsonl").read_text(encoding="utf-8")
        self.assertEqual(ledger.count('"event": "reserve"'), 2)


class Asked(Cli):
    """A31: the model asked. The attempt is kept apart, the dependents are held, and the exit code says so."""

    def setUp(self) -> None:
        super().setUp()
        self.plan.write_text(PLAN + AROUND, encoding="utf-8")

    def _on_disk(self, out=None) -> list[str]:
        out = out or self.out
        return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())

    def _section(self, name: str) -> str:
        """One section of questions.txt: from its heading to the next blank line."""
        text = (self.out / "questions.txt").read_text(encoding="utf-8")
        self.assertEqual(text.count(f"\n{name}"), 1, text)
        return text.split(f"\n{name}", 1)[1].split("\n\n", 1)[0]

    # -- exit 4, one call, the attempt apart, and neither a gate nor a summary, with either runner -- #
    def test_an_ask(self) -> None:
        for runner in ("plain", "langgraph"):
            with self.subTest(runner=runner):
                out = self.home / f"out-{runner}"
                self.asked.clear()
                code, stdout, stderr = self._fake((GOOD + ASK, PROSE), "--runner", runner, out=out)
                self.assertEqual((code, len(self.asked), stderr), (4, 1, ""))
                self.assertEqual(self._on_disk(out), ["attempt/tests/test_count.py", "attempt/timer/count.py",
                                                      "ledger.jsonl", "questions.txt"])
                self.assertIn(str(out / "questions.txt"), stdout)
                self.assertIn("asked 1 question", stdout)

    # -- an ask with no file at all still leaves its questions and its ledger -- #
    def test_an_ask_without_files(self) -> None:
        code, _, stderr = self._fake((ASK,))
        self.assertEqual(code, 4, stderr)
        self.assertEqual(self._on_disk(), ["ledger.jsonl", "questions.txt"])
        self.assertIn("none", self._section("ATTEMPT"))

    # -- each question is shown with its four parts, and with what became of the files that rest on it -- #
    def test_the_questions_are_written_out(self) -> None:
        self._fake((BAD + ASK + ASK.replace("from zero", "from two"),))
        first, second = self._section("QUESTION 1"), self._section("QUESTION 2")
        for expected in ("Count the ticks.", "- from zero", "- from one", "TAKEN FOR NOW: from zero",
                         "timer/count.py", "tests/test_count.py (not in the attempt)"):
            with self.subTest(expected=expected):
                self.assertIn(expected, first)
        self.assertNotIn("timer/count.py (not", first)
        self.assertIn("TAKEN FOR NOW: from two", second)

    # -- the attempt is walled off as a guess -- #
    def test_the_attempt_is_called_a_guess(self) -> None:
        self._fake((BAD + ASK,))
        attempt = self._section("ATTEMPT")
        self.assertIn("guess", attempt)
        self.assertIn("timer/count.py", attempt)

    # -- held: every dependent, over both seams, near or far; computed, never the model's -- #
    def test_the_dependents_are_held(self) -> None:
        self._fake((GOOD + ASK,))
        held = self._section("HELD")
        for node in ("B1", "B2", "B3", "V1"):
            with self.subTest(held=node):
                self.assertIn(f"- {node} [", held)
        for node in ("A0", "A1", "C1", "C2"):
            with self.subTest(not_held=node):
                self.assertNotIn(f"- {node} ", held)

    # -- not affected: the other unfinished nodes, so an unrelated lane goes on -- #
    def test_the_rest_goes_on(self) -> None:
        self._fake((GOOD + ASK,))
        free = self._section("NOT AFFECTED")
        self.assertIn("- C1 [todo] Paint the lid", free)
        for node in ("A0", "A1", "B1", "B2", "B3", "V1", "C2"):
            with self.subTest(node=node):
                self.assertNotIn(f"- {node} ", free)

    # -- a question cannot pass itself off as a computed section: its text never starts a line -- #
    def test_a_question_cannot_write_its_own_heading(self) -> None:
        self._fake((GOOD + ASK.replace("SPEC: Count the ticks.", "SPEC: Count.\nHELD: nothing at all"),))
        self.assertIn("- B1 [", self._section("HELD"))

    # -- a listed word or a hidden character, in a question or in the attempt, is still exit 3 -- #
    def test_the_boundary_covers_an_ask(self) -> None:
        cases = {"word in a question": (GOOD + ASK.replace("from one", "from plumtree"), "the questions line", "BOUNDARY"),
                 "word in the attempt": (GOOD.replace("return 1", "return plumtree") + ASK, "timer/count.py line 2", "BOUNDARY"),
                 "hidden in a question": (GOOD + ASK.replace("from one", "from \u202eone"), "the questions line", "HIDDEN TEXT"),
                 "hidden in the attempt": (GOOD.replace("return 1", "return 1\u200b") + ASK, "timer/count.py line 2",
                                           "HIDDEN TEXT")}
        for label, (answer, place, section) in cases.items():
            with self.subTest(case=label):
                out = self.home / label.replace(" ", "-")
                code, stdout, stderr = self._fake((answer,), out=out)
                self.assertEqual(code, 3, stderr)
                self.assertIn(place, stderr)
                self.assertNotIn(WORD, (stdout + stderr).lower())
                self.assertIn(f"{section}: FAILED", (out / "questions.txt").read_text(encoding="utf-8"))

    # -- a clean ask says that it was checked -- #
    def test_a_clean_ask_was_checked(self) -> None:
        self._fake((GOOD + ASK,))
        text = (self.out / "questions.txt").read_text(encoding="utf-8")
        self.assertIn("BOUNDARY: clean (the attempt and the questions, against 1 pattern)", text)
        self.assertIn("HIDDEN TEXT: none", text)


class After(Cli):
    """A33: --after RUN shows the next run an earlier attempt, walled off as a guess, never the attempt alone."""

    WALL = "EARLIER TRY"

    def setUp(self) -> None:
        super().setUp()
        self.earlier = self.home / "earlier"
        code, _, stderr = self._fake((BAD + ASK,), out=self.earlier)
        self.assertEqual(code, 4, stderr)
        self.asked.clear()

    def _prompt(self, *extra) -> str:
        code, _, stderr = self._fake((GOOD, PROSE), *extra)
        self.assertEqual(code, 0, stderr)
        return self.asked[0].prompt

    def _refused(self, named: str, node="A1", run=None) -> None:
        code, stdout, stderr = self._fake((GOOD, PROSE), "--after", str(run or self.earlier), node=node)
        self.assertEqual((code, self.asked, self.out.exists()), (2, [], False), stderr)
        self.assertIn(named, stderr)
        self.assertNotIn(WORD, (stdout + stderr).lower())

    # -- the questions and the attempt go in behind the wall, after the whole ordinary brief -- #
    def test_questions_and_attempt_behind_the_wall(self) -> None:
        for runner in ("plain", "langgraph"):
            with self.subTest(runner=runner):
                self.asked.clear()
                code, _, stderr = self._fake((GOOD, PROSE), "--after", str(self.earlier), "--runner", runner,
                                             out=self.home / runner)
                self.assertEqual(code, 0, stderr)
                prompt = self.asked[0].prompt
                plain = build_brief(load_plan(self.plan), "A1").as_text()
                self.assertTrue(prompt.startswith(plain))
                walled = prompt.removeprefix(plain)
                self.assertTrue(walled.strip().startswith(self.WALL))
                for expected in ("a guess", "the SPEC is right", "QUESTION 1: Count the ticks.", "- from one",
                                 "TAKEN FOR NOW: from zero", "--- timer/count.py ---\nonly one file\n"):
                    self.assertIn(expected, walled)

    # -- without --after nothing changes, even with an earlier run lying around -- #
    def test_without_it_nothing_changes(self) -> None:
        self.assertEqual(self._prompt(), build_brief(load_plan(self.plan), "A1").as_text())

    # -- only the questions: not the report's other sections, and never the run's path -- #
    def test_only_the_questions_part_of_the_report(self) -> None:
        prompt = self._prompt("--after", str(self.earlier))
        for absent in ("HELD", "NOT AFFECTED", "NEXT:", "BOUNDARY", "do not merge", str(self.home), "FEEDBACK"):
            with self.subTest(absent=absent):
                self.assertNotIn(absent, prompt)

    # -- feedback comes with it: remarks between the questions, and feedback.txt -- #
    def test_feedback_comes_with_it(self) -> None:
        report = self.earlier / "questions.txt"
        report.write_text(report.read_text(encoding="utf-8").replace(
            "TAKEN FOR NOW: from zero", "TAKEN FOR NOW: from zero\n\n>> From one, please."), encoding="utf-8")
        (self.earlier / "feedback.txt").write_text("The names are good, keep them.\n", encoding="utf-8")
        prompt = self._prompt("--after", str(self.earlier))
        self.assertIn(">> From one, please.", prompt)
        self.assertIn("FEEDBACK on that try:\nThe names are good, keep them.", prompt)

    # -- a try that wrote no file still brings its questions -- #
    def test_an_ask_without_files(self) -> None:
        alone = self.home / "alone"
        self._fake((ASK,), out=alone)
        self.asked.clear()
        prompt = self._prompt("--after", str(alone))
        self.assertIn("QUESTION 1: Count the ticks.", prompt)
        self.assertNotIn("--- timer/count.py ---", prompt)

    # -- the summary describes the new draft, so the old guess stays out of its call -- #
    def test_the_summary_never_sees_the_guess(self) -> None:
        self._prompt("--after", str(self.earlier))
        self.assertEqual(len(self.asked), 2)
        self.assertNotIn(self.WALL, self.asked[1].prompt)

    # -- the re-ask still carries it -- #
    def test_the_reask_carries_it(self) -> None:
        self._fake((BAD, GOOD, PROSE), "--after", str(self.earlier))
        self.assertIn(self.WALL, self.asked[1].prompt)

    # -- the dry run shows it -- #
    def test_dry_run_shows_it(self) -> None:
        code, stdout, _ = self._main("--dry-run", "--after", str(self.earlier))
        self.assertEqual(code, 0)
        self.assertIn(self.WALL, stdout)

    # -- another node's run, or the same id in another plan, is refused -- #
    def test_another_nodes_run_is_refused(self) -> None:
        self._refused("A1 ASKED: Tick counter", node="A0")
        self.plan.write_text(PLAN.replace("Tick counter", "Tock counter"), encoding="utf-8")
        self._refused("A1 ASKED: Tick counter")

    # -- a run that did not ask, or no run at all, is refused -- #
    def test_a_run_that_did_not_ask_is_refused(self) -> None:
        drafted = self.home / "drafted"
        self._fake((GOOD, PROSE), out=drafted)
        self.asked.clear()
        for run in (drafted, self.home / "nowhere"):
            with self.subTest(run=run.name):
                self._refused("questions.txt", run=run)

    # -- a report whose questions cannot be found is refused, never sent as if there were none -- #
    def test_a_damaged_report_is_refused(self) -> None:
        report = self.earlier / "questions.txt"
        whole = report.read_text(encoding="utf-8")
        for label, damaged in (("no questions", whole.replace("QUESTION 1:", "Q:")),
                               ("no end", whole.replace("\nATTEMPT:", "\nTRY:"))):
            with self.subTest(case=label):
                report.write_text(damaged, encoding="utf-8")
                self._refused("no questions can be read")

    # -- text that is not text is refused, not half-read -- #
    def test_unreadable_text_is_refused(self) -> None:
        (self.earlier / "feedback.txt").write_bytes(b"\xff\xfe")
        self._refused("feedback.txt")

    # -- a link that leads out of the run is not followed: it could show the model any file -- #
    def test_a_link_out_of_the_run_is_refused(self) -> None:
        (self.home / "private.txt").write_text("mine", encoding="utf-8")
        (self.earlier / "feedback.txt").symlink_to(self.home / "private.txt")
        self._refused("leads out of")

    # -- the boundary check covers all of it before any call -- #
    def test_the_boundary_covers_it(self) -> None:
        for name in ("feedback.txt", "attempt/timer/count.py"):
            with self.subTest(file=name):
                path = self.earlier / name
                before = path.read_text(encoding="utf-8") if path.exists() else ""
                path.write_text("plumtree\n", encoding="utf-8")
                self._refused("the prompt line")
                path.write_text(before, encoding="utf-8")


class RefusedBeforeAnyCall(Cli):
    """Exit 2, nothing asked, nothing written."""

    def _refused(self, code, stderr, named) -> None:
        self.assertEqual(code, 2, stderr)
        self.assertIn(named, stderr)
        self.assertEqual(self.asked, [])

    # -- no live provider exists yet, so a run without scripted answers is refused -- #
    def test_no_provider(self) -> None:
        code, _, stderr = self._main()
        self._refused(code, stderr, "--fake")
        self.assertFalse(self.out.exists())

    # -- DIR must be new -- #
    def test_out_exists(self) -> None:
        self.out.mkdir()
        (self.out / "keep.txt").write_text("mine", encoding="utf-8")
        code, _, stderr = self._fake((GOOD, PROSE))
        self._refused(code, stderr, "already exists")
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["keep.txt"])

    # -- DIR must not sit inside a repository -- #
    def test_out_inside_a_repository(self) -> None:
        (self.home / ".git").mkdir()
        code, _, stderr = self._fake((GOOD, PROSE))
        self._refused(code, stderr, "repository")
        self.assertFalse(self.out.exists())

    # -- an unknown node -- #
    def test_unknown_node(self) -> None:
        code, _, stderr = self._fake((GOOD, PROSE), node="Z9")
        self._refused(code, stderr, "Z9")

    # -- a plan Weaver refuses -- #
    def test_broken_plan(self) -> None:
        self.plan.write_text(PLAN.replace('deps = ["A0"]', 'deps = ["A7"]'), encoding="utf-8")
        code, _, stderr = self._fake((GOOD, PROSE))
        self._refused(code, stderr, "A7")

    # -- a config the loader refuses -- #
    def test_broken_config(self) -> None:
        self.config.write_text(CONFIG.replace("max_timeout_s = 120\n", ""), encoding="utf-8")
        code, _, stderr = self._fake((GOOD, PROSE))
        self._refused(code, stderr, "max_timeout_s")

    # -- without --config and without the default file, the run is refused and names both -- #
    def test_no_config_anywhere(self) -> None:
        code, _, stderr = self._fake((GOOD, PROSE), config=False)
        self._refused(code, stderr, "--config")
        self.assertIn(str(self.user_home / ".config" / "tailorbird" / "config.toml"), stderr)
        self.assertFalse(self.out.exists())

    # -- scripted answers must be a list of strings -- #
    def test_bad_answers(self) -> None:
        path = self.home / "answers.json"
        for name, text in {"not JSON": "[", "not a list": '{"a": 1}', "a number": '["ok", 3]',
                           "empty": "[]"}.items():
            with self.subTest(name):
                path.write_text(text, encoding="utf-8")
                code, _, stderr = self._main("--fake", str(path))
                self._refused(code, stderr, "answers")

    # -- an unknown runner -- #
    def test_unknown_runner(self) -> None:
        code, _, stderr = self._fake((GOOD, PROSE), "--runner", "fast")
        self._refused(code, stderr, "fast")

    # -- the cap refuses the first call: still nothing was asked -- #
    def test_cap_refuses_first_call(self) -> None:
        self.config.write_text(CONFIG.replace('"1.00"', '"0.000001"'), encoding="utf-8")
        code, _, stderr = self._fake((GOOD, PROSE))
        self._refused(code, stderr, "limit")


class OnHold(Cli):
    # -- A32: a node that waits for an answer, its own or one upstream, is refused in every mode -- #
    def test_blocked_is_refused(self) -> None:
        cases = {"A0": ('status = "done"', 'status = "blocked"'),
                 "A1": ('title = "Tick counter"', 'title = "Tick counter"\nstatus = "blocked"')}
        for blocked, (old, new) in cases.items():
            for mode in (("--dry-run",), ("--fake", str(self._answers(GOOD, PROSE))), ("--live",)):
                with self.subTest(blocked=blocked, mode=mode[0]):
                    self.plan.write_text(PLAN.replace(old, new), encoding="utf-8")
                    code, _, stderr = self._main(*mode)
                    self.assertEqual((code, self.asked, self.out.exists()), (2, [], False), stderr)
                    self.assertIn(f"blocked in the plan: {blocked} (", stderr)


class DefaultConfig(Cli):
    """Without --config, the run reads ~/.config/tailorbird/config.toml, with the same checks."""

    def setUp(self) -> None:
        super().setUp()
        self.default = self.user_home / ".config" / "tailorbird" / "config.toml"
        self.default.parent.mkdir(parents=True)

    # -- the default file is used when --config is left out -- #
    def test_default_used(self) -> None:
        self.default.write_text(CONFIG, encoding="utf-8")
        code, _, stderr = self._fake((GOOD, PROSE), config=False)
        self.assertEqual(code, 0, stderr)
        self.assertTrue((self.out / "summary.txt").is_file())

    # -- an incomplete default file is refused as loudly as one named with --config -- #
    def test_incomplete_default_refused(self) -> None:
        self.default.write_text(CONFIG.replace("max_timeout_s = 120\n", ""), encoding="utf-8")
        code, _, stderr = self._fake((GOOD, PROSE), config=False)
        self.assertEqual(code, 2, stderr)
        self.assertIn("max_timeout_s", stderr)
        self.assertIn(str(self.default), stderr)
        self.assertEqual(self.asked, [])

    # -- --config wins over the default, even when the default is fine: no silent fallback -- #
    def test_explicit_config_wins(self) -> None:
        self.default.write_text(CONFIG, encoding="utf-8")
        self.config.write_text(CONFIG.replace("max_timeout_s = 120\n", ""), encoding="utf-8")
        code, _, stderr = self._fake((GOOD, PROSE))
        self.assertEqual(code, 2, stderr)
        self.assertIn(str(self.config), stderr)
        self.assertEqual(self.asked, [])

    # -- a good --config is used even when the default file is broken -- #
    def test_explicit_config_skips_a_broken_default(self) -> None:
        self.default.write_text("not toml [", encoding="utf-8")
        code, _, stderr = self._fake((GOOD, PROSE))
        self.assertEqual(code, 0, stderr)

    # -- the dry run reads the default too -- #
    def test_dry_run_uses_default(self) -> None:
        self.default.write_text(CONFIG, encoding="utf-8")
        code, stdout, stderr = self._main("--dry-run", config=False)
        self.assertEqual(code, 0, stderr)
        self.assertIn("DRY RUN", stdout)


class GraphRunner(Cli):
    # -- the graph runner, asked for by name, gives the same outputs -- #
    def test_same_outputs(self) -> None:
        code, stdout, stderr = self._fake((GOOD, PROSE), "--runner", "langgraph")
        self.assertEqual(code, 0, stderr)
        self.assertIn("langgraph", stdout)
        self.assertIn(PROSE, (self.out / "summary.txt").read_text(encoding="utf-8"))


class LiveRun(Cli):
    """--live: the real provider, behind the cap, on the real ledger, against a stub transport here."""

    def setUp(self) -> None:
        super().setUp()
        # AMBIENT: the SDK's ANTHROPIC_* variables and the key. Defence: all stripped, a fake key set; HOME
        # is already the test's own folder (Cli.setUp), so the "real" ledger is a file inside it. The
        # transport is a stub and the suite runs offline: nothing can leave the machine.
        for name in [name for name in os.environ if name.startswith(("ANTHROPIC_", "TAILORBIRD_"))]:
            del os.environ[name]
        os.environ["TAILORBIRD_API_KEY"] = "sk-test-not-a-real-key-0000"
        self.ledger = self.user_home / ".local" / "state" / "tailorbird" / "ledger.jsonl"
        # A24: a live run never creates its ledger; `init-ledger` does, once, as a person would.
        from tailorbird.__main__ import main

        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["init-ledger"]), 0)
        self.config.write_text(CONFIG.replace("thinking_budget = 1000", "thinking_budget = 0"), encoding="utf-8")
        self.sent = []
        self.replies = []
        import httpx2

        from tailorbird import anthropic_provider as module

        real = module.anthropic_provider

        def stubbed(ledger, cap):
            return real(ledger, cap, http_client=httpx2.Client(transport=httpx2.MockTransport(self._handler)))

        patcher = mock.patch.object(module, "anthropic_provider", stubbed)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _handler(self, request):
        import httpx2

        self.sent.append(request)
        reply = self.replies[len(self.sent) - 1] if len(self.sent) <= len(self.replies) else (500, "no reply")
        status, text = reply
        if status != 200:
            return httpx2.Response(status, json={"type": "error", "error": {"type": "api_error", "message": text}})
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "small-model",
            "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 50}})

    def _live(self, *replies, out=None, **kwargs):
        self.replies = [(200, reply) if isinstance(reply, str) else reply for reply in replies]
        return self._main("--live", out=out, **kwargs)

    def _events(self) -> list[str]:
        return [json.loads(line)["event"] for line in self.ledger.read_text(encoding="utf-8").splitlines()]

    # -- a live run writes the summary, and every call is in the real ledger -- #
    def test_live_run(self) -> None:
        code, stdout, stderr = self._live(GOOD, PROSE)
        self.assertEqual(code, 0, stderr)
        self.assertIn(PROSE, (self.out / "summary.txt").read_text(encoding="utf-8"))
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(sorted(self._events()), ["reserve", "reserve", "settle", "settle"])
        self.assertIn("live", stdout)
        self.assertIn(str(self.ledger), stdout)

    # -- A33: what --source and --after add reaches the real provider, not only the check before it -- #
    def test_source_and_after_reach_the_model(self) -> None:
        earlier, source = self.home / "earlier", self.home / "source"
        self._fake((BAD + ASK,), out=earlier)
        (source / "timer").mkdir(parents=True)
        (source / "timer" / "clock.py").write_text("def made_up_tick() -> int:\n    return 0\n", encoding="utf-8")
        self.replies = [(200, GOOD), (200, PROSE)]
        code, _, stderr = self._main("--live", "--source", str(source), "--after", str(earlier))
        self.assertEqual(code, 0, stderr)
        sent = self.sent[0].content.decode("utf-8")
        self.assertIn("made_up_tick", sent)
        self.assertIn("EARLIER TRY", sent)

    # -- A35: an edit reaches the real provider whole with the flag, and nothing is sent without it -- #
    def test_send_files_live(self) -> None:
        source = self.home / "source"
        (source / "timer").mkdir(parents=True)
        (source / "timer" / "clock.py").write_text("def tick(): ...\n", encoding="utf-8")
        (source / "timer" / "count.py").write_text("made_up_body = 1\n    return 0\n", encoding="utf-8")
        self.replies = [(200, SendFiles.EDIT), (200, PROSE)]
        code, _, stderr = self._main("--live", "--source", str(source))
        self.assertEqual((code, self.sent, self._events()), (2, [], []), stderr)
        code, _, stderr = self._main("--live", "--source", str(source), "--send-files")
        self.assertEqual(code, 0, stderr)
        self.assertIn("made_up_body", self.sent[0].content.decode("utf-8"))

    # -- A31: a live ask is one call on the real ledger, which is named and never copied -- #
    def test_a_live_ask(self) -> None:
        code, stdout, stderr = self._live(GOOD + ASK, PROSE)
        self.assertEqual((code, len(self.sent), sorted(self._events())), (4, 1, ["reserve", "settle"]), stderr)
        self.assertIn(str(self.ledger), stdout)
        self.assertFalse((self.out / "ledger.jsonl").exists())

    # -- A13: a brief carrying a word on the boundary list never reaches the transport -- #
    def test_boundary_refused_before_sending(self) -> None:
        self.plan.write_text(PLAN.replace('notes = "Count the ticks', 'notes = "Plumtree: count the ticks'),
                             encoding="utf-8")
        code, _, stderr = self._main("--live")
        self.assertEqual(code, 2, stderr)
        self.assertIn("boundary", stderr)
        self.assertEqual(self.sent, [])
        self.assertEqual(self._events(), [])  # nothing was reserved

    # -- A24: no ledger, no call; a live run never starts a fresh month by itself -- #
    def test_missing_ledger_refused(self) -> None:
        self.ledger.unlink()  # the test's own file, made by setUp
        code, _, stderr = self._live(GOOD, PROSE)
        self.assertEqual(code, 2, stderr)
        self.assertIn("init-ledger", stderr)
        self.assertEqual(self.sent, [])
        self.assertFalse(self.ledger.exists())

    # -- A24: init-ledger creates the ledger once and never replaces it -- #
    def test_init_ledger_never_replaces(self) -> None:
        from tailorbird.__main__ import main

        self._live(GOOD, PROSE)
        before = self.ledger.read_text(encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            code = main(["init-ledger"])
        self.assertEqual(code, 2, stderr.getvalue())
        self.assertIn("already exists", stderr.getvalue())
        self.assertEqual(self.ledger.read_text(encoding="utf-8"), before)

    # -- A13: a live draft carrying the word is never sent back for its summary -- #
    def test_boundary_guards_every_live_call(self) -> None:
        tainted = GOOD.replace("def count():\n    return 1\n", "def count():\n    # plumtree\n    return 1\n")
        code, stdout, stderr = self._live(tainted, PROSE)
        self.assertEqual(code, 3, stderr)
        self.assertEqual(len(self.sent), 1)  # the coder only
        self.assertIn("timer/count.py line 2", stderr)
        self.assertNotIn(WORD, (stdout + stderr).lower())
        self.assertEqual(sorted(self._events()), ["reserve", "settle"])

    # -- the real ledger is appended to, never replaced, across runs -- #
    def test_ledger_kept_across_runs(self) -> None:
        self._live(GOOD, PROSE)
        self.sent.clear()
        code, _, stderr = self._live(GOOD, PROSE, out=self.home / "out2")
        self.assertEqual(code, 0, stderr)
        self.assertEqual(self._events().count("reserve"), 4)

    # -- the live ledger is not copied into the output: it holds every run, not this one -- #
    def test_ledger_not_copied(self) -> None:
        self._live(GOOD, PROSE)
        self.assertFalse((self.out / "ledger.jsonl").exists())

    # -- --live with --fake or --dry-run is refused: one mode per run -- #
    def test_one_mode_only(self) -> None:
        answers = self._answers(GOOD, PROSE)
        for extra in (("--fake", str(answers)), ("--dry-run",)):
            with self.subTest(extra[0]):
                code, _, stderr = self._main("--live", *extra)
                self.assertEqual(code, 2)
                self.assertIn("not allowed with", stderr)
        self.assertEqual(self.sent, [])

    # -- no key: refused before anything is sent, exit 2 -- #
    def test_no_key(self) -> None:
        del os.environ["TAILORBIRD_API_KEY"]
        code, _, stderr = self._live(GOOD, PROSE)
        self.assertEqual(code, 2, stderr)
        self.assertIn("TAILORBIRD_API_KEY", stderr)
        self.assertEqual(self.sent, [])
        self.assertFalse(self.out.exists())

    # -- the cap refuses the first call: exit 2, nothing sent -- #
    def test_cap_refuses_first_call(self) -> None:
        self.config.write_text(self.config.read_text(encoding="utf-8").replace('"1.00"', '"0.000001"'),
                               encoding="utf-8")
        code, _, stderr = self._live(GOOD, PROSE)
        self.assertEqual(code, 2, stderr)
        self.assertIn("limit", stderr)
        self.assertEqual(self.sent, [])

    # -- a thinking budget is refused before the cap reserves anything -- #
    def test_thinking_budget_refused_up_front(self) -> None:
        self.config.write_text(CONFIG, encoding="utf-8")  # the coder's thinking_budget is 1000
        code, _, stderr = self._live(GOOD, PROSE)
        self.assertEqual(code, 2, stderr)
        self.assertIn("thinking_budget", stderr)
        self.assertEqual(self.sent, [])
        self.assertFalse(self.ledger.exists() and "reserve" in self._events())

    # -- the API fails on the first call: a model was asked, so exit 3 -- #
    def test_api_error_after_sending(self) -> None:
        code, _, stderr = self._live((500, "busy"))
        self.assertEqual(code, 3, stderr)
        self.assertIn("after 1 model call", stderr)
        self.assertEqual(len(self.sent), 1)

    # -- a live run never touches the scripted provider -- #
    def test_no_scripted_answers_used(self) -> None:
        self._live(GOOD, PROSE)
        self.assertEqual(self.asked, [])


class Source(Cli):
    """--source DIR: the interfaces of the files a node builds on go into its prompt, read-only."""

    def setUp(self) -> None:
        super().setUp()
        self.source = self.home / "source"
        (self.source / "timer").mkdir(parents=True)
        (self.source / "timer" / "clock.py").write_text(
            "class Clock:\n    def ticks(self) -> int:\n        return 0\n", encoding="utf-8")

    # -- the first call's prompt carries the upstream interface -- #
    def test_prompt_carries_interfaces(self) -> None:
        code, _, stderr = self._fake((GOOD, PROSE), "--source", str(self.source))
        self.assertEqual(code, 0, stderr)
        prompt = self.asked[0].prompt
        self.assertIn("INTERFACES", prompt)
        self.assertIn("def ticks(self) -> int", prompt)
        self.assertNotIn("return 0", prompt)

    # -- the graph runner carries it too: both runners build the brief the same way -- #
    def test_graph_runner_carries_interfaces(self) -> None:
        code, _, stderr = self._fake((GOOD, PROSE), "--runner", "langgraph", "--source", str(self.source))
        self.assertEqual(code, 0, stderr)
        self.assertIn("def ticks(self) -> int", self.asked[0].prompt)

    # -- the dry run shows it too -- #
    def test_dry_run_shows_interfaces(self) -> None:
        code, stdout, stderr = self._main("--dry-run", "--source", str(self.source))
        self.assertEqual(code, 0, stderr)
        self.assertIn("def ticks(self) -> int", stdout)

    # -- without --source, the prompt is as before -- #
    def test_no_source_no_section(self) -> None:
        self._fake((GOOD, PROSE))
        self.assertNotIn("INTERFACES", self.asked[0].prompt)

    # -- a source that does not hold the upstream files is refused before any call -- #
    def test_bad_source_refused(self) -> None:
        for source, named in ((self.home / "absent", "not a folder"), (self.home, "timer/clock.py")):
            with self.subTest(str(source)):
                code, _, stderr = self._fake((GOOD, PROSE), "--source", str(source), out=self.home / "o")
                self.assertEqual(code, 2, stderr)
                self.assertIn(named, stderr)
                self.assertEqual(self.asked, [])


class SendFiles(Cli):
    """A35: a declared file that exists in --source makes the run an edit, and it goes out only when told so."""

    OLD = ("def count():\n    return 0\n" + "".join(f"\n\ndef other_{n}():\n    pass\n" for n in range(3))
           + "\n\nold_body = 1\n")
    EDIT = ("=== EDIT: timer/count.py ===\n=== FIND ===\n    return 0\n=== REPLACE ===\n    return new_body\n"
            "=== END EDIT ===\n=== FILE: tests/test_count.py ===\nimport unittest\n=== END FILE ===\n")

    def setUp(self) -> None:
        super().setUp()
        self.source = self.home / "source"
        (self.source / "timer").mkdir(parents=True)
        (self.source / "timer" / "clock.py").write_text("def tick(): ...\n", encoding="utf-8")
        (self.source / "timer" / "count.py").write_text(self.OLD, encoding="utf-8")
        self.args = ("--source", str(self.source))

    def _refused(self, result, *named) -> None:
        code, _, stderr = result
        self.assertEqual(code, 2, stderr)
        for text in named:
            self.assertIn(text, stderr)
        self.assertEqual(self.asked, [])
        self.assertFalse(self.out.exists())

    # -- without the flag: refused before any call, naming what would go out -- #
    def test_refused_without_the_flag(self) -> None:
        self._refused(self._fake((GOOD, PROSE), *self.args),
                      f"timer/count.py ({len(self.OLD)} bytes)", "--send-files")

    # -- with it: whole in the prompt, and on record in gate.txt -- #
    def test_sent_and_recorded(self) -> None:
        code, _, stderr = self._fake((self.EDIT, PROSE), *self.args, "--send-files")
        self.assertEqual(code, 0, stderr)
        self.assertIn(self.OLD, self.asked[0].prompt)
        gate = (self.out / "gate.txt").read_text(encoding="utf-8")
        self.assertIn(f"SENT WHOLE to the model, bodies included:\n- timer/count.py ({len(self.OLD)} bytes)", gate)

    def test_an_ask_records_it_too(self) -> None:
        code, _, stderr = self._fake((self.EDIT + ASK,), *self.args, "--send-files")
        self.assertEqual(code, 4, stderr)
        self.assertIn("SENT WHOLE", (self.out / "questions.txt").read_text(encoding="utf-8"))

    def test_a_run_that_sent_none_says_nothing(self) -> None:
        (self.source / "timer" / "count.py").unlink()
        code, _, stderr = self._fake((GOOD, PROSE), *self.args, "--send-files")
        self.assertEqual(code, 0, stderr)
        self.assertNotIn("SENT WHOLE", (self.out / "gate.txt").read_text(encoding="utf-8"))

    # -- the summary call is about the change: it gets the diff, not the file a second time -- #
    def test_the_summary_gets_the_change_and_not_the_whole_file(self) -> None:
        self._fake((self.EDIT, PROSE), *self.args, "--send-files")
        prompt = self.asked[1].prompt
        self.assertIn("-    return 0\n+    return new_body\n", prompt)
        self.assertNotIn("old_body", prompt)
        self.assertIn("--- tests/test_count.py ---\nimport unittest\n", prompt)

    def _bytes(self, folder: Path) -> dict:
        return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}

    # -- A36: the source is left alone, and changes.diff applied to it gives the workspace -- #
    def test_the_diff_takes_the_source_to_the_workspace(self) -> None:
        before = self._bytes(self.source)
        code, stdout, stderr = self._fake((self.EDIT, PROSE), *self.args, "--send-files")
        self.assertEqual(code, 0, stderr)
        self.assertEqual(self._bytes(self.source), before)
        diff = self.out / "changes.diff"
        self.assertIn(str(diff), stdout)
        workspace = self._bytes(self.out / "workspace")
        self.assertIn(b"return new_body", workspace["timer/count.py"])
        self.assertIn(b"old_body = 1", workspace["timer/count.py"])
        applied = subprocess.run(["git", "apply", str(diff)], cwd=self.source, capture_output=True, timeout=30)
        self.assertEqual(applied.returncode, 0, applied.stderr)
        self.assertEqual(self._bytes(self.source), {**before, **workspace})

    def test_the_gate_holds_the_hash_of_the_version_edited(self) -> None:
        self._fake((self.EDIT, PROSE), *self.args, "--send-files")
        digest = hashlib.sha256((self.source / "timer" / "count.py").read_bytes()).hexdigest()
        self.assertIn(digest, (self.out / "gate.txt").read_text(encoding="utf-8"))

    def test_a_run_of_new_files_leaves_no_diff(self) -> None:
        self._fake((GOOD, PROSE))
        self.assertFalse((self.out / "changes.diff").exists())

    # -- the preview shows the instructions the run would send, the edit rules included -- #
    def test_dry_run_shows_the_edit_instructions(self) -> None:
        self.assertIn(coder.SYSTEM + coder.EDITING, self._main("--dry-run", *self.args)[1])
        self.assertNotIn("=== END EDIT ===", self._main("--dry-run")[1])

    # -- a dry run stays on the machine, so it needs no consent; it lists what a run would send -- #
    def test_dry_run_lists(self) -> None:
        for extra, asks in (((), True), (("--send-files",), False)):
            with self.subTest(extra=extra):
                code, stdout, stderr = self._main("--dry-run", *self.args, *extra)
                self.assertEqual(code, 0, stderr)
                self.assertIn(self.OLD, stdout)
                self.assertIn(f"WOULD GO OUT WHOLE, bodies included:\n- timer/count.py ({len(self.OLD)} bytes)", stdout)
                self.assertEqual("sends them only with --send-files" in stdout, asks)
                self.assertEqual(self.asked, [])

    def test_dry_run_of_a_new_file_lists_nothing(self) -> None:
        self.assertNotIn("WOULD GO OUT WHOLE", self._main("--dry-run")[1])

    # -- not through the graph runner, with or without consent, previewed or run -- #
    def test_the_graph_runner_is_refused(self) -> None:
        graph = ("--runner", "langgraph")
        self._refused(self._fake((GOOD, PROSE), *self.args, *graph), "plain runner")
        self._refused(self._fake((GOOD, PROSE), *self.args, *graph, "--send-files"), "plain runner")
        self._refused(self._main("--dry-run", *self.args, *graph), "plain runner")

    def test_the_graph_runner_refuses_without_the_command_line(self) -> None:
        from tailorbird.brief import BriefError
        from tailorbird.config import load_config
        from tailorbird.pipeline import run_pipeline

        config = load_config(self.config)
        with self.assertRaises(BriefError):
            run_pipeline(load_plan(self.plan), "A1", self.out / "workspace", FakeProvider([GOOD, PROSE]),
                         config.coder, config.synth, "langgraph", source=self.source, send_files=True)
        self.assertEqual(self.asked, [])

    # -- a caller that is not the command line has to say yes as well -- #
    def test_the_pipeline_refuses_by_itself(self) -> None:
        from tailorbird.brief import BriefError
        from tailorbird.config import load_config
        from tailorbird.pipeline import run_pipeline

        config = load_config(self.config)
        with self.assertRaises(BriefError):
            run_pipeline(load_plan(self.plan), "A1", self.out / "workspace", FakeProvider([GOOD, PROSE]),
                         config.coder, config.synth, source=self.source)
        self.assertEqual(self.asked, [])

    # -- the flag alone names nothing to send -- #
    def test_the_flag_needs_a_source(self) -> None:
        self._refused(self._fake((GOOD, PROSE), "--send-files"), "--source")

    # -- consent is not a pass through the boundary: a listed word in the file stops the run -- #
    def test_the_boundary_covers_the_file(self) -> None:
        (self.source / "timer" / "count.py").write_text(f"# {WORD}\n", encoding="utf-8")
        self._refused(self._fake((GOOD, PROSE), *self.args, "--send-files"), "boundary")


class DryRun(Cli):
    def setUp(self) -> None:
        super().setUp()
        self.code, self.stdout, self.stderr = self._main("--dry-run")
        self.prompt = build_brief(load_plan(self.plan), "A1").as_text()

    # -- exit 0, and says that nothing was asked -- #
    def test_exit_zero(self) -> None:
        self.assertEqual(self.code, 0, self.stderr)
        self.assertIn("no model is asked", self.stdout)

    # -- nothing is asked and nothing is written -- #
    def test_no_call_no_files(self) -> None:
        self.assertEqual(self.asked, [])
        self.assertFalse(self.out.exists())

    # -- the first call is shown in full: its system text and its prompt -- #
    def test_prints_first_call(self) -> None:
        self.assertIn(coder.SYSTEM, self.stdout)
        self.assertIn(self.prompt, self.stdout)

    # -- the first call's worst case: input bytes + framing, output + thinking -- #
    def test_first_call_cost(self) -> None:
        input_bound = len(coder.SYSTEM.encode()) + len(self.prompt.encode()) + 200
        worst = (input_bound * Decimal("0.10") + (4000 + 1000) * Decimal("0.50")) / 1_000_000
        self.assertIn(_usd(worst), self.stdout)

    # -- the whole run's bound: two coder calls and one summary, each with input at the price's limit -- #
    def test_whole_run_bound(self) -> None:
        coder_call = (100000 * Decimal("0.10") + 5000 * Decimal("0.50")) / 1_000_000
        summary_call = (100000 * Decimal("0.10") + 800 * Decimal("0.50")) / 1_000_000
        self.assertIn(_usd(2 * coder_call + summary_call), self.stdout)
        self.assertIn("3 calls", self.stdout)

    # -- the price is shown with its date and source, and the limit beside it -- #
    def test_price_provenance(self) -> None:
        for shown in ("20261103", "a made-up price list", "$1.00"):
            self.assertIn(shown, self.stdout)

    # -- a dry run refuses what the run would refuse: DIR inside a repository -- #
    def test_refuses_out_inside_a_repository(self) -> None:
        (self.home / ".git").mkdir()
        code, _, stderr = self._main("--dry-run", out=self.home / "out3")
        self.assertEqual(code, 2, stderr)
        self.assertIn("repository", stderr)

    # -- a dry run needs no scripted answers, and a given file is not read -- #
    def test_fake_not_read(self) -> None:
        code, _, stderr = self._main("--dry-run", "--fake", str(self.home / "absent.json"),
                                     out=self.home / "out2")
        self.assertEqual(code, 0, stderr)
        self.assertEqual(self.asked, [])


class Boundary(Cli):
    """A13: no word on the boundary list goes out, and a draft or summary carrying one fails, saying where.

    The patterns are the union of the config's `boundary_patterns` and every `--patterns FILE`. No
    pattern at all, a missing file or a file without patterns is refused: never read as "clean".
    """

    def _refused_at_origin(self, code, stdout, stderr, named) -> None:
        self.assertEqual(code, 2, stderr)
        self.assertIn("boundary", stderr)
        self.assertIn(named, stderr)
        self.assertNotIn(WORD, (stdout + stderr).lower())
        self.assertEqual(self.asked, [])
        self.assertFalse(self.out.exists())

    def _plan_with(self, old: str, new: str) -> None:
        self.plan.write_text(PLAN.replace(old, new), encoding="utf-8")

    # -- no patterns anywhere: refused in every mode -- #
    def test_no_patterns_refused(self) -> None:
        for mode in (("--fake", str(self._answers(GOOD, PROSE))), ("--dry-run",), ("--live",)):
            with self.subTest(mode=mode[0]):
                code, stdout, stderr = self._main(*mode, patterns=False)
                self._refused_at_origin(code, stdout, stderr, "no boundary patterns")

    # -- a pattern file that is missing or holds no pattern: refused -- #
    def test_unusable_file_refused(self) -> None:
        empty = self.home / "empty.txt"
        empty.write_text("# nothing yet\n", encoding="utf-8")
        for path in (self.home / "absent.txt", empty):
            with self.subTest(path=path.name):
                self.patterns = path
                code, stdout, stderr = self._fake((GOOD, PROSE))
                self._refused_at_origin(code, stdout, stderr, path.name)

    # -- the word in the node's notes, a dependency's title, or an interface: refused, in every mode -- #
    def test_brief_with_the_word_refused(self) -> None:
        source = self.home / "source"
        (source / "timer").mkdir(parents=True)
        (source / "timer" / "clock.py").write_text("def plumtree_tick() -> int:\n    return 0\n", encoding="utf-8")
        cases = {
            "notes": (('notes = "Count the ticks', 'notes = "Plumtree: count the ticks'), ()),
            "dependency title": (('title = "Clock source"', 'title = "Plum tree clock source"'), ()),
            "interface": (("", ""), ("--source", str(source))),
        }
        for name, ((old, new), extra) in cases.items():
            for mode in (("--fake", str(self._answers(GOOD, PROSE))), ("--dry-run",)):
                with self.subTest(case=name, mode=mode[0]):
                    self._plan_with(old, new)
                    code, stdout, stderr = self._main(*mode, *extra)
                    self._refused_at_origin(code, stdout, stderr, "prompt line")

    # -- A18: the word only in a dependent's title, which the summary's facts carry: refused before any call -- #
    def test_facts_with_the_word_refused(self) -> None:
        for mode in (("--dry-run",), ("--fake", str(self._answers(GOOD, PROSE)))):  # dry run first: it never makes out/
            with self.subTest(mode=mode[0]):
                self._plan_with('title = "v0.1"', 'title = "v0.1 for the plum tree crowd"')
                code, stdout, stderr = self._main(*mode)
                self._refused_at_origin(code, stdout, stderr, "the plan's facts line")

    # -- A20: the word only in an unrelated overlap's reason, which the gate's text carries: refused before any call -- #
    def test_plan_checks_with_the_word_refused(self) -> None:
        unrelated = "".join(f'\n[[node]]\nid = "{n}"\ntitle = "{n}"\ngroup = "{g}"\nscope = "L"\namount = "1"\n'
                            f'complexity = "T"\nfiles = ["other/shared.py"]\n' for n, g in (("B1", "x"), ("B2", "y")))
        overlap = ('\n[[overlap]]\nfile = "other/shared.py"\nnodes = ["B1", "B2"]\n'
                   'reason = "both only read the plum tree table"\n')
        for mode in (("--dry-run",), ("--fake", str(self._answers(GOOD, PROSE)))):  # dry run first: it never makes out/
            with self.subTest(mode=mode[0]):
                self.plan.write_text(PLAN + unrelated + overlap, encoding="utf-8")
                code, stdout, stderr = self._main(*mode)
                self._refused_at_origin(code, stdout, stderr, "the plan's checks line")

    # -- the config's list and the run line's list are one: a word on either is caught -- #
    def test_config_and_flag_united(self) -> None:
        (self.home / "config_list.txt").write_text("quince\n", encoding="utf-8")
        self.config.write_text(CONFIG.replace("max_timeout_s = 120\n",
                                              'max_timeout_s = 120\nboundary_patterns = "config_list.txt"\n'),
                               encoding="utf-8")
        for note, patterns in (("Quince", True), ("Plumtree", True), ("Quince", False)):
            with self.subTest(note=note, flag=patterns):
                self._plan_with('notes = "Count the ticks', f'notes = "{note}: count the ticks')
                code, _, stderr = self._fake((GOOD, PROSE), patterns=patterns)
                self.assertEqual(code, 2, stderr)
                self.assertIn("boundary", stderr)
                self.assertEqual(self.asked, [])

    # -- the config's list alone is enough -- #
    def test_config_alone(self) -> None:
        self.config.write_text(CONFIG.replace("max_timeout_s = 120\n",
                                              'max_timeout_s = 120\nboundary_patterns = "patterns.txt"\n'),
                               encoding="utf-8")
        code, _, stderr = self._fake((GOOD, PROSE), patterns=False)
        self.assertEqual(code, 0, stderr)

    # -- a draft carrying the word: the summary call is never made, and the files are named -- #
    def test_draft_with_the_word(self) -> None:
        tainted = GOOD.replace("def count():\n    return 1\n", "def count():\n    # plumtree\n    return 1\n")
        for runner in ("plain", "langgraph"):
            with self.subTest(runner=runner):
                out = self.home / f"out-{runner}"
                self.asked.clear()
                code, stdout, stderr = self._fake((tainted, PROSE), "--runner", runner, out=out)
                self.assertEqual(code, 3, stderr)
                self.assertEqual(len(self.asked), 1)  # the coder only: the draft never went back out
                self.assertIn("boundary", stderr)
                self.assertIn("timer/count.py line 2", stderr)
                self.assertNotIn(WORD, (stdout + stderr).lower())
                self.assertFalse((out / "summary.txt").exists())

    # -- a summary carrying the word: written for the reader, but the gate fails and names it -- #
    def test_summary_with_the_word(self) -> None:
        code, stdout, stderr = self._fake((GOOD, "The counter is drafted, plumtree."))
        self.assertEqual(code, 3, stderr)
        self.assertEqual(len(self.asked), 2)
        gate = (self.out / "gate.txt").read_text(encoding="utf-8")
        self.assertIn("BOUNDARY: FAILED", gate)
        self.assertIn("the summary line", gate)
        self.assertNotIn(WORD, gate.lower())
        self.assertIn("the summary line", stderr)
        self.assertNotIn(WORD, (stdout + stderr).lower())

    # -- A15: a cross-project handle in the brief is refused before any call, and never shown -- #
    def test_handle_in_brief_refused(self) -> None:
        # Only placeholders the repository's own scan allows appear in this file.
        self._plan_with('notes = "Count the ticks', 'notes = "Per billing:D-12, count the ticks')
        for mode in (("--fake", str(self._answers(GOOD, PROSE))), ("--dry-run",)):
            with self.subTest(mode=mode[0]):
                code, stdout, stderr = self._main(*mode)
                self._refused_at_origin(code, stdout, stderr, "handle")
                self.assertNotIn("billing", stdout + stderr)

    # -- A15: an allowed handle passes, from the run line or the config; the lists are one -- #
    def test_allowed_handle_passes(self) -> None:
        self._plan_with('notes = "Count the ticks', 'notes = "Per project:D-3 and proj:T-1, count the ticks')
        (self.home / "allowed_a.txt").write_text("project:D-3\n", encoding="utf-8")
        (self.home / "allowed_b.txt").write_text("proj:T-1\n", encoding="utf-8")
        self.config.write_text(CONFIG.replace("max_timeout_s = 120\n",
                                              'max_timeout_s = 120\nallowed_handles = "allowed_a.txt"\n'),
                               encoding="utf-8")
        code, _, stderr = self._fake((GOOD, PROSE), "--allowed-handles", str(self.home / "allowed_b.txt"))
        self.assertEqual(code, 0, stderr)
        self.assertEqual(len(self.asked), 2)

    # -- A15: one list alone does not cover a handle the other holds -- #
    def test_allowed_lists_are_needed_together(self) -> None:
        self._plan_with('notes = "Count the ticks', 'notes = "Per project:D-3 and proj:T-1, count the ticks')
        (self.home / "allowed_b.txt").write_text("proj:T-1\n", encoding="utf-8")
        code, stdout, stderr = self._fake((GOOD, PROSE), "--allowed-handles", str(self.home / "allowed_b.txt"))
        self._refused_at_origin(code, stdout, stderr, "handle not on the allowed list")
        self.assertIn("the prompt line", stderr)

    # -- A15: a missing allowed list is refused -- #
    def test_missing_allowed_list_refused(self) -> None:
        code, stdout, stderr = self._fake((GOOD, PROSE), "--allowed-handles", str(self.home / "gone.txt"))
        self._refused_at_origin(code, stdout, stderr, "gone.txt")

    # -- A15: a draft citing a handle is never sent back, and the file and line are named -- #
    def test_handle_in_draft(self) -> None:
        tainted = GOOD.replace("def count():\n    return 1\n", "def count():\n    # billing:D-12\n    return 1\n")
        code, stdout, stderr = self._fake((tainted, PROSE))
        self.assertEqual(code, 3, stderr)
        self.assertEqual(len(self.asked), 1)
        self.assertIn("timer/count.py line 2", stderr)
        self.assertNotIn("billing", stdout + stderr)

    # -- a clean run says nothing about the boundary in its gate but that it was checked -- #
    def test_clean_run_checked(self) -> None:
        code, _, stderr = self._fake((GOOD, PROSE))
        self.assertEqual(code, 0, stderr)
        self.assertIn("BOUNDARY: clean", (self.out / "gate.txt").read_text(encoding="utf-8"))


class AsAProgram(unittest.TestCase):
    """`python -m tailorbird` as its own process, so what it loads can be seen."""

    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.home = Path(holder.name)
        (self.home / "plan.toml").write_text(PLAN, encoding="utf-8")
        (self.home / "config.toml").write_text(CONFIG, encoding="utf-8")
        (self.home / "answers.json").write_text(json.dumps([GOOD, PROSE]), encoding="utf-8")
        (self.home / "patterns.txt").write_text(PATTERNS, encoding="utf-8")
        self.environment = {name: value for name, value in os.environ.items() if name not in TRACING}
        self.environment["LANGSMITH_ENDPOINT"] = NOWHERE

    def _program(self, *argv) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-m", "tailorbird", *argv], cwd=ROOT, env=self.environment,
                              capture_output=True, text=True, timeout=60)

    # -- no arguments: exit 2 with the usage -- #
    def test_no_arguments(self) -> None:
        done = self._program()
        self.assertEqual(done.returncode, 2)
        self.assertIn("usage", done.stderr)

    # -- a default run loads nothing of the graph framework -- #
    def test_plain_run_loads_no_framework(self) -> None:
        script = ("import sys\nfrom tailorbird.__main__ import main\n"
                  f"code = main(sys.argv[1:])\n"
                  "print('LOADED', sorted(m for m in sys.modules if m.split('.')[0] in ('langgraph', 'langsmith', 'langchain_core')))\n"
                  "sys.exit(code)\n")
        home = self.home
        done = subprocess.run([sys.executable, "-c", script, "run", str(home / "plan.toml"), "A1",
                               "--out", str(home / "out"), "--config", str(home / "config.toml"),
                               "--patterns", str(home / "patterns.txt"), "--fake", str(home / "answers.json")],
                              cwd=ROOT, env=self.environment, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("LOADED []", done.stdout)

    # -- tracing switched on: refused loudly, before any call, nothing written -- #
    # AMBIENT: the environment, cached by the tracing client at first read. Defence: its own process
    # for each variable, since switching one on inside a process that has already read it would go
    # unseen by guard and client alike, and the test could not fail.
    def test_tracing_refused(self) -> None:
        for variable in TRACING:
            with self.subTest(variable):
                self.environment[variable] = "true"
                out = self.home / f"out-{variable}"
                done = self._program("run", str(self.home / "plan.toml"), "A1", "--out", str(out),
                                     "--config", str(self.home / "config.toml"),
                                     "--patterns", str(self.home / "patterns.txt"),
                                     "--fake", str(self.home / "answers.json"), "--runner", "langgraph")
                del self.environment[variable]
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertIn("no model was asked", done.stderr)
                self.assertIn("tracing", done.stderr)
                self.assertFalse(out.exists())

    # -- the module runs as a program end to end -- #
    def test_runs(self) -> None:
        done = self._program("run", str(self.home / "plan.toml"), "A1", "--out", str(self.home / "out"),
                             "--config", str(self.home / "config.toml"), "--fake", str(self.home / "answers.json"),
                             "--patterns", str(self.home / "patterns.txt"))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue((self.home / "out" / "summary.txt").exists())


if __name__ == "__main__":
    unittest.main()
