"""The pipeline has two runners: a plain loop by default, and the graph for whoever asks for it."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

from weaver import parse_plan

from tailorbird.coder import CoderError, CoderSettings
from tailorbird.provider import FakeProvider, ProviderError, Response, Usage
from tailorbird.synthesizer import SynthSettings

ROOT = Path(__file__).resolve().parent.parent
NOWHERE = "http://127.0.0.1:9"
ASSESSED = {"scope": "L", "amount": "F", "complexity": "E"}
GOOD = ("=== FILE: timer/count.py ===\ndef count():\n    return 1\n=== END FILE ===\n"
        "=== FILE: tests/test_count.py ===\nimport unittest\n=== END FILE ===\n")
BAD = "=== FILE: timer/count.py ===\nmarker-of-first-answer\n=== END FILE ===\n"
ASK = ("=== QUESTION ===\nSPEC: Count the ticks.\nREADINGS:\n- from zero\n- from one\nTAKEN: from zero\n"
       "FILES: timer/count.py, tests/test_count.py\n=== END QUESTION ===\n")
PROSE = "The counter is drafted."
REFUSAL = Response("", Usage(5, 0, 0), stop_reason="refusal")
CODER = CoderSettings("coder-model", 4000, 1000, 90.0)
SYNTH = SynthSettings("synth-model", 800, 0, 60.0)
SCENARIOS = {"happy path": (GOOD, PROSE), "one re-ask": (BAD, GOOD, PROSE),
             "stopped at the bound": (BAD, BAD, GOOD, PROSE), "refusal": (REFUSAL, GOOD, PROSE),
             "an ask": (GOOD + ASK, PROSE), "an ask with one file": (BAD + ASK, PROSE),
             "an ask alone": (ASK, PROSE), "an ask after a re-ask": (BAD, GOOD + ASK, PROSE)}


def _plan():
    nodes = [
        {"id": "A0", "title": "Clock source", "status": "done", "files": ["timer/clock.py"]},
        {"id": "A1", "title": "Tick counter", "deps": ["A0"],
         "files": ["timer/count.py", "tests/test_count.py"],
         "verify": "python -m unittest tests.test_count", "notes": "Count ticks."},
        {"id": "A2", "title": "Countdown", "deps": ["A1"], "files": ["timer/countdown.py"]},
        {"id": "V1", "title": "v0.1", "kind": "release", "deps": ["A2"], "verify": "tag"},
    ]
    return parse_plan({"plan": {"schema": 3, "title": "Tea timer"},
                       "node": [{**ASSESSED, **node} for node in nodes]})


class Runners(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.home = Path(holder.name)

    def _run(self, answers, name="run1", node="A1", provider=None, **kwargs):
        from tailorbird.pipeline import run_pipeline

        self.provider = provider or FakeProvider(answers)
        return run_pipeline(_plan(), node, self.home / name, self.provider, CODER, SYNTH, **kwargs)

    def _told(self, answers, runner: str) -> dict:
        """Everything a run reports and leaves behind, with the folder name taken out."""
        self.runs = getattr(self, "runs", 0) + 1
        folder = self.home / f"run{self.runs}"
        run = self._run(answers, name=f"{folder.name}/workspace", runner=runner)
        files = {str(p.relative_to(folder)): p.read_text() for p in sorted(folder.rglob("*")) if p.is_file()}
        return {
            "ok": run.ok, "asked": run.asked, "questions": run.coded.questions, "attempted": run.coded.attempted,
            "brief": run.brief.as_text(), "facts": run.facts.as_text(),
            "coder": (run.coded.ok, run.coded.refused, run.coded.attempts, run.coded.problems,
                      run.coded.written, run.coded.usage, run.coded.answers),
            "gate": run.gate and (run.gate.node_id, run.gate.verify, run.gate.files, run.gate.links),
            "summary": run.summary and (run.summary.prose, run.summary.unknown_names, run.summary.refused),
            "requests": [(r.model, r.system, r.prompt.replace(str(folder), "<workspace>"), r.max_tokens)
                         for r in self.provider.requests],
            "files": files,
        }


class TheSameEitherWay(Runners):
    def test_both_runners_tell_the_same_story(self) -> None:
        for name, answers in SCENARIOS.items():
            with self.subTest(scenario=name):
                plain, graph = self._told(answers, "plain"), self._told(answers, "langgraph")
                for part in plain:
                    with self.subTest(scenario=name, part=part):
                        self.assertEqual(plain[part], graph[part])

    def test_the_scenarios_end_as_they_should(self) -> None:
        expected = {"happy path": (True, 1, 2), "one re-ask": (True, 2, 3),
                    "stopped at the bound": (False, 2, 2), "refusal": (False, 1, 1),
                    # A31: an ask makes no summary call, and is never asked again.
                    "an ask": (False, 1, 1), "an ask with one file": (False, 1, 1),
                    "an ask alone": (False, 1, 1), "an ask after a re-ask": (False, 2, 2)}
        both = ["tests/test_count.py", "timer/count.py"]
        left = {"happy path": ("workspace", both), "one re-ask": ("workspace", both), "an ask": ("attempt", both),
                "an ask with one file": ("attempt", both[1:]), "an ask after a re-ask": ("attempt", both)}
        for name, answers in SCENARIOS.items():
            with self.subTest(scenario=name):
                told = self._told(answers, "plain")
                self.assertEqual((told["ok"], told["coder"][2], len(told["requests"])), expected[name])
                self.assertEqual(told["gate"] is not None, told["ok"])
                self.assertEqual(told["asked"], name.startswith("an ask"))
                folder, files = left.get(name, ("", []))
                self.assertEqual(sorted(told["files"]), [f"{folder}/{file}" for file in files])


class ThePlainRunner(Runners):
    def test_it_is_the_default(self) -> None:
        from tailorbird import pipeline

        with mock.patch.object(pipeline, "_run_graph", side_effect=AssertionError("the graph ran")):
            self.assertTrue(self._run((GOOD, PROSE)).ok)

    def test_the_graph_runs_only_when_asked_for_by_name(self) -> None:
        from tailorbird import pipeline

        with mock.patch.object(pipeline, "_run_plain", side_effect=AssertionError("the loop ran")):
            self.assertTrue(self._run((GOOD, PROSE), runner="langgraph").ok)

    def test_an_unknown_runner_is_refused_before_any_call(self) -> None:
        from tailorbird.pipeline import PipelineError

        for runner in ("graph", "LangGraph", "", None):
            with self.subTest(runner=runner), self.assertRaises(PipelineError):
                self._run((GOOD, PROSE), runner=runner)
            self.assertEqual(self.provider.requests, [])
            self.assertEqual(list(self.home.iterdir()), [])

    def test_every_call_passes_through_the_spend_cap(self) -> None:
        from tailorbird.spend import CapConfig, CappedProvider, Price, create_ledger

        ledger = self.home / "state" / "ledger.jsonl"
        create_ledger(ledger)
        price = Price(Decimal("0.10"), Decimal("0.50"), 100_000, "20261207", "a price list")
        capped = CappedProvider(FakeProvider([BAD, GOOD, PROSE]), ledger, CapConfig(
            Decimal("1.00"), {"coder-model": price, "synth-model": price}, 120.0))
        self.assertTrue(self._run((), provider=capped).ok)
        self.assertEqual(ledger.read_text().count('"event": "reserve"'), 3)

    def test_a_failing_provider_is_not_called_again(self) -> None:
        class Failing:
            calls = 0

            def complete(self, request):
                self.calls += 1
                raise ProviderError("the service is down")

        failing = Failing()
        with self.assertRaises(ProviderError):
            self._run((), provider=failing)
        self.assertEqual(failing.calls, 1)

    def test_a_run_that_cannot_end_well_is_refused_before_any_call(self) -> None:
        from tailorbird.brief import BriefError

        (self.home / "run1").mkdir()
        with self.assertRaises(CoderError):
            self._run((GOOD, PROSE))
        with self.assertRaises(BriefError):
            self._run((GOOD, PROSE), name="run2", node="V1")
        self.assertEqual(self.provider.requests, [])


class TheFrameworkStaysOut(unittest.TestCase):
    """Each case is its own process (tests/probe_run.py), so what got loaded can be counted."""

    def _probe(self, runner: str, **environment: str) -> dict:
        # AMBIENT: the environment, cached by the tracing client at first read, and which modules are
        # already loaded. Defence: a fresh process per case, framework variables stripped, endpoint at a
        # closed local port.
        env ={name: value for name, value in os.environ.items()
               if not name.startswith(("LANGSMITH_", "LANGCHAIN_", "LANGGRAPH_", "OTEL_"))}
        env.update({"PYTHONPATH": str(ROOT), "LANGSMITH_ENDPOINT": NOWHERE, "LANGCHAIN_ENDPOINT": NOWHERE,
                    **environment})
        done = subprocess.run([sys.executable, str(ROOT / "tests" / "probe_run.py"), "none", "reask", runner],
                              env=env, cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr[-800:])
        return json.loads(done.stdout.strip().splitlines()[-1])

    def test_a_plain_run_loads_nothing_of_the_graph_framework_and_stays_quiet(self) -> None:
        self.assertEqual(self._probe("plain"), {"outcome": "ok", "calls": 3, "events": [], "threads": [],
                                                "traced": False, "framework_modules": 0})

    def test_a_graph_run_does_load_it(self) -> None:
        # The other half of the claim above: the count can tell the two apart.
        self.assertGreater(self._probe("langgraph")["framework_modules"], 0)

    def test_a_plain_run_has_nothing_that_could_trace_so_the_switch_changes_nothing(self) -> None:
        found = self._probe("plain", LANGSMITH_TRACING="true")
        self.assertEqual((found["outcome"], found["events"], found["threads"], found["framework_modules"]),
                         ("ok", [], [], 0))

    def test_a_graph_run_still_refuses_while_tracing_is_on(self) -> None:
        found = self._probe("langgraph", LANGSMITH_TRACING="true")
        self.assertEqual((found["outcome"], found["calls"], found["events"]), ("PipelineError", 0, []))


if __name__ == "__main__":
    unittest.main()
