"""A pipeline run computes and does nothing else: no connection, no lookup, no process, no thread.

Each case runs tests/probe_run.py as its own process, with the tracing client
pointed at a closed local port, so a failure here cannot leave the machine.
"""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOWHERE = "http://127.0.0.1:9"
QUIET = {"events": [], "threads": [], "traced": False}
FRAMEWORK_PREFIXES = ("LANGSMITH_", "LANGCHAIN_", "LANGGRAPH_", "OTEL_")


def _probe(switch: str = "none", answers: str = "happy", **environment: str) -> dict:
    # AMBIENT: the environment, cached by the tracing client at first read, and the network a traced run
    # would reach. Defence: each case is a fresh process with every framework variable stripped and the
    # endpoint at a closed local port; run the suite inside `unshare -r -n`.
    env ={name: value for name, value in os.environ.items() if not name.startswith(FRAMEWORK_PREFIXES)}
    env.update({"PYTHONPATH": str(ROOT), "LANGSMITH_ENDPOINT": NOWHERE, "LANGCHAIN_ENDPOINT": NOWHERE,
                **environment})
    done = subprocess.run([sys.executable, str(ROOT / "tests" / "probe_run.py"), switch, answers, "langgraph"],
                          env=env, cwd=ROOT, capture_output=True, text=True, timeout=60)
    if done.returncode:
        raise AssertionError(f"the probe itself failed:\n{done.stderr[-800:]}")
    found = json.loads(done.stdout.strip().splitlines()[-1])
    found.pop("framework_modules")  # the graph runner loads the framework; tests/test_pipeline.py counts it
    return found


class QuietRun(unittest.TestCase):
    def test_a_run_reaches_for_nothing_outside_itself(self) -> None:
        for answers, calls in (("happy", 2), ("reask", 3)):
            with self.subTest(answers=answers):
                self.assertEqual(_probe(answers=answers),
                                 {**QUIET, "outcome": "ok", "calls": calls})

    def test_tracing_switched_on_in_the_environment_is_refused_and_stays_quiet(self) -> None:
        for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
            with self.subTest(variable=name):
                self.assertEqual(_probe(**{name: "true"}),
                                 {**QUIET, "outcome": "PipelineError", "calls": 0})

    def test_tracing_switched_on_by_the_calling_code_is_refused_and_stays_quiet(self) -> None:
        for switch in ("context", "global"):
            with self.subTest(switch=switch):
                self.assertEqual(_probe(switch=switch), {**QUIET, "outcome": "PipelineError", "calls": 0})

    def test_with_the_refusal_taken_away_a_traced_environment_still_sends_nothing(self) -> None:
        for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
            with self.subTest(variable=name):
                self.assertEqual(_probe(switch="unguarded", **{name: "true"}),
                                 {**QUIET, "outcome": "ok", "calls": 2})

    def test_a_tracer_the_calling_code_holds_is_never_shown_the_run(self) -> None:
        # The framework's own switch is invisible to its is-tracing-on question, so the run
        # is not refused. The switch also opens a connection by itself, with nothing run
        # inside it, so the events prove nothing here; what counts is that its tracer saw no run.
        found = _probe(switch="core")
        self.assertEqual((found["outcome"], found["calls"], found["traced"]), ("ok", 2, False))


class StepLimit(unittest.TestCase):
    def test_the_environment_cannot_cut_a_run_short(self) -> None:
        for limit in ("1", "5", "8"):
            with self.subTest(limit=limit):
                found = _probe(answers="reask", LANGGRAPH_DEFAULT_RECURSION_LIMIT=limit)
                self.assertEqual((found["outcome"], found["calls"]), ("ok", 3))

    def test_the_limit_is_the_longest_run_and_one_step_to_spare(self) -> None:
        from tailorbird.coder import MAX_ATTEMPTS
        from tailorbird.graph import STEP_LIMIT

        longest = len(("brief", "write", "gate", "summary")) + MAX_ATTEMPTS * len(("coder", "check"))
        self.assertEqual(STEP_LIMIT, longest + 1)


if __name__ == "__main__":
    unittest.main()
