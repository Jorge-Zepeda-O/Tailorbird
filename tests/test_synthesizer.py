"""The synthesizer: a model writes the summary prose, the facts beside it are computed."""

import tempfile
import unittest
from pathlib import Path

from weaver import parse_plan

from tailorbird.brief import build_brief
from tailorbird.coder import CoderSettings, run_coder
from tailorbird.consequences import compute_consequences
from tailorbird.gate import manual_gate
from tailorbird.provider import FakeProvider, Response, Usage

ASSESSED = {"scope": "L", "amount": "F", "complexity": "E"}
COUNT_SOURCE = "def count():\n    return 'unmistakable-count-body'\n"
TEST_SOURCE = "import unittest  # unmistakable-test-body\n"


def _plan():
    nodes = [
        {"id": "A0", "title": "Clock source", "status": "done", "files": ["timer/clock.py"]},
        {"id": "A1", "title": "Tick counter", "deps": ["A0"],
         "files": ["timer/count.py", "tests/test_count.py"],
         "verify": "python -m unittest tests.test_count", "notes": "Count ticks."},
        {"id": "A2", "title": "Countdown", "deps": ["A1"], "files": ["timer/countdown.py"]},
        {"id": "B7", "title": "Unrelated", "files": ["other/thing.py"]},
        {"id": "V1", "title": "v0.1", "kind": "release", "deps": ["A2"], "verify": "tag"},
    ]
    return parse_plan({"plan": {"schema": 3, "title": "Tea timer"},
                       "node": [{**ASSESSED, **node} for node in nodes]})


def _settings(**changes):
    from tailorbird.synthesizer import SynthSettings

    fields = {"model": "small-model", "max_tokens": 800, "thinking_budget": 0, "timeout_s": 60.0}
    return SynthSettings(**{**fields, **changes})


class Stage(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.home = Path(holder.name)
        self.plan = _plan()
        self.brief = build_brief(self.plan, "A1")
        answer = (f"=== FILE: timer/count.py ===\n{COUNT_SOURCE}=== END FILE ===\n"
                  f"=== FILE: tests/test_count.py ===\n{TEST_SOURCE}=== END FILE ===\n")
        self.coded = run_coder(self.brief, FakeProvider([answer]), self.home / "run1",
                               CoderSettings("small-model", 4000, 0, 90.0))
        self.gate = manual_gate(self.plan, "A1", self.coded.workspace)
        self.facts = compute_consequences(self.plan, "A1")

    def _run(self, *answers, coded=None):
        from tailorbird.synthesizer import synthesize

        self.provider = FakeProvider(answers)
        return synthesize(self.plan, self.brief, coded or self.coded, self.gate, self.facts,
                          self.provider, _settings())


class TheCall(Stage):
    def test_one_call_with_the_settings(self) -> None:
        self._run("A short summary.")
        (request,) = self.provider.requests
        self.assertEqual((request.model, request.max_tokens, request.thinking_budget, request.timeout_s),
                         ("small-model", 800, 0, 60.0))

    def test_the_model_is_given_the_brief_the_files_the_gate_and_the_facts(self) -> None:
        self._run("A short summary.")
        prompt = self.provider.requests[0].prompt
        for expected in (self.brief.as_text(), self.gate.as_text(local=False), self.facts.as_text(),
                         "timer/count.py", "unmistakable-count-body", "unmistakable-test-body"):
            with self.subTest(expected=expected[:30]):
                self.assertIn(expected, prompt)

    # -- A25: the workspace's local path never goes to the model -- #
    def test_the_workspace_path_is_not_sent(self) -> None:
        self._run("A short summary.")
        prompt = self.provider.requests[0].prompt
        self.assertNotIn(str(self.gate.workspace), prompt)
        self.assertNotIn("WORKSPACE:", prompt)

    def test_only_the_files_the_coder_wrote_are_read(self) -> None:
        (self.coded.workspace / "stray.py").write_text("unmistakable-stray-body")
        self._run("A short summary.")
        self.assertNotIn("unmistakable-stray-body", self.provider.requests[0].prompt)

    def test_the_model_is_told_to_stay_inside_the_facts(self) -> None:
        self._run("A short summary.")
        self.assertIn("only", self.provider.requests[0].system.lower())
        self.assertIn("facts", self.provider.requests[0].system.lower())

    def test_a_failed_coder_run_is_refused_before_any_call(self) -> None:
        from tailorbird.synthesizer import SynthError

        failed = run_coder(self.brief, FakeProvider(["nothing", "nothing"]), self.home / "run2",
                           CoderSettings("small-model", 4000, 0, 90.0))
        with self.assertRaises(SynthError):
            self._run("must not be reached", coded=failed)
        self.assertEqual(self.provider.requests, [])


class TheFacts(Stage):
    def test_the_facts_section_does_not_depend_on_what_the_model_wrote(self) -> None:
        first = self._run("One thing.").facts_text
        second = self._run("Something else entirely, naming Z99 and ghost/file.py.").facts_text
        self.assertEqual(first, second)

    def test_the_facts_section_holds_the_written_files_the_gate_and_the_consequences(self) -> None:
        facts_text = self._run("A short summary.").facts_text
        for expected in ("WRITTEN:\n- timer/count.py\n- tests/test_count.py",
                         self.gate.as_text(local=False).strip(), self.facts.as_text().strip()):
            with self.subTest(expected=expected[:30]):
                self.assertIn(expected, facts_text)

    def test_the_prose_is_kept_as_the_model_gave_it_minus_outer_blank_space(self) -> None:
        self.assertEqual(self._run("\n  A short summary.\nSecond line.  \n\n").prose,
                         "A short summary.\nSecond line.")


class ThePostCheck(Stage):
    def _flags(self, prose: str) -> tuple[str, ...]:
        return self._run(prose).unknown_names

    def test_names_truth_table(self) -> None:
        cases = {
            "the node itself": ("This builds A1.", ()),
            "a dependent": ("A2 builds on it, and V1 waits.", ()),
            "something it builds on": ("It uses A0 for time.", ()),
            "its own files": ("See timer/count.py and tests/test_count.py.", ()),
            "a node of the plan that the facts do not mention": ("B7 is affected.", ("B7",)),
            "an invented node": ("A9 will need changes.", ("A9",)),
            "a real file the facts do not mention": ("It edits other/thing.py.", ("other/thing.py",)),
            "an invented path": ("See timer/ghost.py.", ("timer/ghost.py",)),
            "a bare file name": ("See ghost.py.", ("ghost.py",)),
            "a file named without its folder": ("See count.py.", ("count.py",)),
            "names inside punctuation": ("Affected: (A9), `timer/ghost.py`, and \"B7\".",
                                         ("A9", "timer/ghost.py", "B7")),
            "a name at the end of a sentence": ("It changes timer/ghost.py.", ("timer/ghost.py",)),
            "the same name twice": ("A9 here, A9 there.", ("A9",)),
            "ordinary words and numbers": ("E.g. Python 3.12 counts 10 ticks, i.e. v0.1 of it.", ()),
            "an invented node with a longer number": ("A12 will need changes.", ("A12",)),
            "small-letter words with digits": ("Use utf8 at x2 speed.", ()),
            "a bare file ending": ("Every .py file here is new.", ()),
            "nothing named": ("It counts ticks.", ()),
            # A17: a name joined to punctuation that is not at the word's edge.
            "a possessive": ("A9's change is large.", ("A9",)),
            "two nodes joined by a slash": ("A9/B7 together.", ("A9", "B7")),
            "a dash between words": ("A9—and more.", ("A9",)),
            "a line number": ("See timer/ghost.py:12 first.", ("timer/ghost.py",)),
            "an anchor": ("See timer/ghost.py#L3 first.", ("timer/ghost.py",)),
            "known names in the same shapes": ("A1's files, A0/A2, timer/count.py:3 and timer/count.py#L1.", ()),
        }
        for label, (prose, expected) in cases.items():
            with self.subTest(case=label):
                self.assertEqual(self._flags(prose), expected)

    def test_a_file_the_gate_listed_is_known_even_if_undeclared(self) -> None:
        (self.coded.workspace / "extra.py").write_text("x")
        self.gate = manual_gate(self.plan, "A1", self.coded.workspace)
        self.assertEqual(self._flags("There is also extra.py."), ())

    def test_flagging_never_changes_the_prose_and_never_asks_again(self) -> None:
        summary = self._run("A9 will need changes.", "a second answer")
        self.assertEqual((summary.prose, len(self.provider.requests)), ("A9 will need changes.", 1))


class TheOutcome(Stage):
    def test_a_refusal_leaves_no_prose_but_keeps_the_facts(self) -> None:
        summary = self._run(Response("I cannot", Usage(5, 2, 0), stop_reason="refusal"), "retry")
        self.assertEqual((summary.refused, summary.prose, len(self.provider.requests)), (True, "", 1))
        self.assertIn("WRITTEN:", summary.facts_text)

    def test_a_cut_off_summary_is_marked(self) -> None:
        summary = self._run(Response("It counts", Usage(5, 2, 0), stop_reason="max_tokens"))
        self.assertEqual((summary.truncated, summary.refused), (True, False))

    def test_a_normal_summary_is_neither_refused_nor_cut_off(self) -> None:
        summary = self._run(Response("It counts ticks.", Usage(50, 20, 0)))
        self.assertEqual((summary.refused, summary.truncated, summary.usage),
                         (False, False, Usage(50, 20, 0)))


class AsText(Stage):
    def test_the_prose_is_labelled_as_model_written_and_the_facts_as_computed(self) -> None:
        text = self._run("It counts ticks.").as_text()
        for expected in ("SUMMARY of A1: Tick counter",
                         "(written by a model; check it against the facts below)\n> It counts ticks.",
                         "FACTS (computed from the plan and the workspace; no model wrote these)\nWRITTEN:"):
            with self.subTest(expected=expected[:30]):
                self.assertIn(expected, text)

    def test_flagged_names_get_their_own_section_only_when_there_are_any(self) -> None:
        self.assertNotIn("NOT IN THE FACTS", self._run("It counts ticks.").as_text())
        self.assertIn("NAMES IN THE SUMMARY THAT ARE NOT IN THE FACTS:\n- A9\n- timer/ghost.py",
                      self._run("A9 and timer/ghost.py.").as_text())

    def test_a_refusal_and_a_cut_off_are_said_in_words(self) -> None:
        refused = self._run(Response("", Usage(1, 0, 0), stop_reason="refusal")).as_text()
        cut = self._run(Response("It counts", Usage(1, 1, 0), stop_reason="max_tokens")).as_text()
        self.assertIn("(no summary: the model refused)", refused)
        self.assertIn("It counts\n(the summary was cut off at the output limit)", cut)


if __name__ == "__main__":
    unittest.main()
