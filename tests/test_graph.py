"""The pipeline graph: the stages wired in order, with one bounded re-ask of the coder."""

import ast
import os
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

from weaver import parse_plan

from tailorbird.coder import CoderError, CoderSettings
from tailorbird.provider import FakeProvider, ProviderError, Response, Usage
from tailorbird.synthesizer import SynthSettings

ASSESSED = {"scope": "L", "amount": "F", "complexity": "E"}
GOOD = ("=== FILE: timer/count.py ===\ndef count():\n    return 1\n=== END FILE ===\n"
        "=== FILE: tests/test_count.py ===\nimport unittest\n=== END FILE ===\n")
BAD = "=== FILE: timer/count.py ===\nmarker-of-first-answer\n=== END FILE ===\n"
PROSE = "The counter is drafted."
NOWHERE = "http://127.0.0.1:9"
TRACING_VARIABLES = ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2")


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


CODER = CoderSettings("coder-model", 4000, 1000, 90.0)
SYNTH = SynthSettings("synth-model", 800, 0, 60.0)


def _clear_tracing_cache() -> None:
    # AMBIENT: the environment. The tracing client caches every variable it reads (get_env_var is
    # lru_cached), so a variable set after the first read would reach neither the guard nor the client.
    # Defence: cleared before and after every test here; a refusal test that does see "true" proves the
    # clear took effect. Without it, a refusal test cannot fail.
    from langsmith.utils import get_env_var

    get_env_var.cache_clear()


class Pipeline(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.home = Path(holder.name)
        self.workspace = self.home / "run1"
        quiet = mock.patch.dict(os.environ)
        quiet.start()
        self.addCleanup(quiet.stop)
        for name in TRACING_VARIABLES:
            os.environ.pop(name, None)
        # If the guard under test ever fails, a trace must not leave this machine.
        os.environ["LANGSMITH_ENDPOINT"] = os.environ["LANGCHAIN_ENDPOINT"] = NOWHERE
        _clear_tracing_cache()
        self.addCleanup(_clear_tracing_cache)

    def _run(self, *answers, node="A1", provider=None, workspace=None):
        from tailorbird.graph import run_graph

        self.provider = provider or FakeProvider(answers)
        return run_graph(_plan(), node, workspace or self.workspace, self.provider, CODER, SYNTH)

    def _on_disk(self) -> list[str]:
        return sorted(str(p.relative_to(self.home)) for p in self.home.rglob("*") if p.is_file())

    def _capped(self, *answers, limit="1.00"):
        from tailorbird.spend import CapConfig, CappedProvider, Price, create_ledger

        self.ledger = self.home / "state" / "ledger.jsonl"
        create_ledger(self.ledger)
        price = Price(Decimal("0.10"), Decimal("0.50"), 100_000, "20261207", "a price list")
        self.inner = FakeProvider(answers)
        return CappedProvider(self.inner, self.ledger, CapConfig(
            Decimal(limit), {"coder-model": price, "synth-model": price}, 120.0))

    def _reserved(self) -> int:
        return self.ledger.read_text().count('"event": "reserve"')


class HappyPath(Pipeline):
    def test_every_stage_runs_once_in_order(self) -> None:
        run = self._run(GOOD, PROSE)
        self.assertTrue(run.ok)
        self.assertEqual([request.model for request in self.provider.requests],
                         ["coder-model", "synth-model"])
        self.assertEqual((run.coded.ok, run.coded.attempts, run.coded.workspace),
                         (True, 1, self.workspace))
        self.assertEqual(self._on_disk(), ["run1/tests/test_count.py", "run1/timer/count.py"])

    def test_each_stage_is_handed_what_the_stages_before_it_produced(self) -> None:
        run = self._run(GOOD, PROSE)
        self.assertEqual((run.brief.id, run.facts.id, run.gate.node_id, run.summary.node_id),
                         ("A1", "A1", "A1", "A1"))
        self.assertEqual(run.gate.workspace, self.workspace)
        self.assertEqual(sorted(run.gate.files), ["tests/test_count.py", "timer/count.py"])
        self.assertEqual(run.summary.prose, PROSE)
        self.assertIn("A2", run.summary.facts_text)

    def test_the_coder_is_sent_the_brief_and_its_own_settings(self) -> None:
        run = self._run(GOOD, PROSE)
        coder, synth = self.provider.requests
        self.assertEqual(coder.prompt, run.brief.as_text())
        self.assertEqual((coder.max_tokens, coder.thinking_budget, coder.timeout_s), (4000, 1000, 90.0))
        self.assertEqual((synth.max_tokens, synth.thinking_budget, synth.timeout_s), (800, 0, 60.0))


class BoundedReAsk(Pipeline):
    def test_a_failed_answer_gets_one_reask_naming_the_failing_items(self) -> None:
        run = self._run(BAD, GOOD, PROSE)
        self.assertEqual((run.ok, run.coded.attempts, len(self.provider.requests)), (True, 2, 3))
        reask = self.provider.requests[1].prompt
        for expected in ("declared file 'tests/test_count.py' is missing", "marker-of-first-answer",
                         run.brief.as_text()):
            with self.subTest(expected=expected[:40]):
                self.assertIn(expected, reask)
        self.assertEqual((self.workspace / "timer/count.py").read_text(), "def count():\n    return 1\n")

    def test_the_run_stops_after_the_bound_and_nothing_else_is_asked(self) -> None:
        run = self._run(BAD, BAD, GOOD, PROSE)
        self.assertEqual((run.ok, run.coded.ok, run.coded.attempts, len(self.provider.requests)),
                         (False, False, 2, 2))
        self.assertEqual(run.coded.problems, ("declared file 'tests/test_count.py' is missing",))
        self.assertEqual((run.gate, run.summary), (None, None))
        self.assertEqual(self._on_disk(), [])

    def test_a_refusal_ends_the_run_with_no_second_call(self) -> None:
        run = self._run(Response("", Usage(5, 0, 0), stop_reason="refusal"), GOOD, PROSE)
        self.assertEqual((run.ok, run.coded.refused, run.coded.attempts, len(self.provider.requests)),
                         (False, True, 1, 1))
        self.assertEqual((run.gate, run.summary), (None, None))
        self.assertEqual(self._on_disk(), [])

    def test_a_failing_provider_is_not_called_again(self) -> None:
        class Failing:
            calls = 0

            def complete(self, request):
                self.calls += 1
                raise ProviderError("the service is down")

        failing = Failing()
        with self.assertRaises(ProviderError):
            self._run(provider=failing)
        self.assertEqual(failing.calls, 1)
        self.assertEqual(self._on_disk(), [])

    def test_a_failing_summary_call_is_not_made_again(self) -> None:
        # A19: "retries nothing" holds at every stage, not only at the coder's first call.
        class FailsAtTheSummary:
            calls = 0

            def complete(self, request):
                self.calls += 1
                if self.calls == 1:
                    return FakeProvider([GOOD]).complete(request)
                raise ProviderError("the service is down")

        failing = FailsAtTheSummary()
        with self.assertRaises(ProviderError):
            self._run(provider=failing)
        self.assertEqual(failing.calls, 2)  # the coder's one call, and the summary's one, never repeated


class TheCap(Pipeline):
    def test_every_pass_through_the_coder_is_reserved_and_so_is_the_summary(self) -> None:
        cases = {"happy path": ((GOOD, PROSE), 2), "one re-ask": ((BAD, GOOD, PROSE), 3),
                 "stopped at the bound": ((BAD, BAD), 2)}
        for name, (answers, expected) in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as folder:
                self.home = Path(folder)
                self._run(provider=self._capped(*answers), workspace=self.home / "run1")
                self.assertEqual((self._reserved(), len(self.inner.requests)), (expected, expected))

    def test_a_refusal_by_the_cap_stops_the_run_before_the_model_is_called(self) -> None:
        from tailorbird.spend import SpendRefused

        with self.assertRaises(SpendRefused):
            self._run(provider=self._capped(GOOD, PROSE, limit="0.000001"))
        self.assertEqual(self.inner.requests, [])
        self.assertEqual(self._on_disk(), ["state/ledger.jsonl"])


class RefusedBeforeAnyCall(Pipeline):
    def _assert_no_call(self, error, **kwargs):
        with self.assertRaises(error) as caught:
            self._run(GOOD, PROSE, **kwargs)
        self.assertEqual(self.provider.requests, [])
        return str(caught.exception)

    def test_an_existing_workspace_is_refused(self) -> None:
        self.workspace.mkdir()
        self._assert_no_call(CoderError)

    def test_a_release_node_is_refused(self) -> None:
        from tailorbird.brief import BriefError

        self._assert_no_call(BriefError, node="V1")

    def test_a_run_that_would_be_traced_to_an_outside_service_is_refused(self) -> None:
        from tailorbird.graph import PipelineError

        for name in TRACING_VARIABLES:
            with self.subTest(variable=name), mock.patch.dict(os.environ, {name: "true"}):
                _clear_tracing_cache()
                self.assertIn("tracing", self._assert_no_call(PipelineError))
                self.assertEqual(self._on_disk(), [])
            _clear_tracing_cache()

    def test_the_graph_itself_cannot_be_built_while_tracing_is_on(self) -> None:
        from tailorbird.graph import PipelineError, build_pipeline

        with mock.patch.dict(os.environ, {"LANGSMITH_TRACING": "true"}):
            _clear_tracing_cache()
            with self.assertRaises(PipelineError):
                build_pipeline(FakeProvider([GOOD, PROSE]), CODER, SYNTH)


class OnlyTheGraphIsBorrowed(Pipeline):
    def test_no_model_class_of_the_framework_is_constructed(self) -> None:
        from langchain_core.language_models import BaseLanguageModel

        with mock.patch.object(BaseLanguageModel, "__init__", autospec=True) as constructed:
            self.assertTrue(self._run(BAD, GOOD, PROSE).ok)
        constructed.assert_not_called()

    def test_the_package_imports_the_graph_builder_and_nothing_else_of_the_framework(self) -> None:
        import tailorbird

        allowed = {"tailorbird/graph.py": {"langgraph.graph", "langsmith.utils", "langsmith.run_helpers"},
                   "tailorbird/anthropic_provider.py": {"anthropic"}}  # A5: the SDK lives in one file
        package = Path(tailorbird.__file__).parent
        for path in sorted(package.rglob("*.py")):
            name = f"tailorbird/{path.relative_to(package).as_posix()}"
            imported = set()
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    imported |= {alias.name for alias in node.names}
                elif isinstance(node, ast.ImportFrom):
                    imported.add(node.module or "")
            borrowed = {module for module in imported if module.startswith(("lang", "anthropic"))}
            with self.subTest(file=name):
                self.assertLessEqual(borrowed, allowed.get(name, set()))

    def test_the_graph_has_the_planned_shape(self) -> None:
        from tailorbird.graph import build_pipeline

        drawn = build_pipeline(FakeProvider([]), CODER, SYNTH).get_graph()
        self.assertEqual(sorted(drawn.nodes),
                         ["__end__", "__start__", "brief", "check", "coder", "gate", "summary", "write"])
        self.assertEqual(sorted((edge.source, edge.target, edge.conditional) for edge in drawn.edges), [
            ("__start__", "brief", False), ("brief", "coder", False),
            ("check", "coder", True), ("check", "write", True), ("coder", "check", False),
            ("gate", "summary", False), ("summary", "__end__", False),
            ("write", "__end__", True), ("write", "gate", True)])


if __name__ == "__main__":
    unittest.main()
