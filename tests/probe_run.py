"""Run the pipeline once on made-up data and report everything it did besides computing.

Started as its own process by the tests, because the watching has to begin
before anything else is loaded. Prints one JSON line.

usage: probe_run.py SWITCH ANSWERS RUNNER
  SWITCH   how tracing is switched on inside the process: none, core, context or global;
           or unguarded, which removes Tailorbird's refusal and leaves the rest
  ANSWERS  happy or reask
  RUNNER   plain or langgraph
"""

import contextlib
import json
import sys
import tempfile
import threading
from pathlib import Path

# A19: a thread is caught when it starts, not only if it is still alive when the run ends.
REACHING_OUT = ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto",
                "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork",
                "_thread.start_new_thread")
FRAMEWORK = ("langgraph", "langchain", "langsmith")
events: list[str] = []
watching = [False]


def _watch(name: str, args: tuple) -> None:
    if watching[0] and name in REACHING_OUT:
        events.append(f"{name} {args!r}"[:120])


sys.addaudithook(_watch)

from weaver import parse_plan  # noqa: E402

from tailorbird.coder import CoderSettings  # noqa: E402
from tailorbird.pipeline import run_pipeline  # noqa: E402
from tailorbird.provider import FakeProvider  # noqa: E402
from tailorbird.synthesizer import SynthSettings  # noqa: E402

GOOD = "=== FILE: timer/count.py ===\nx = 1\n=== END FILE ===\n"
ANSWERS = {"happy": [GOOD, "Drafted."], "reask": ["no blocks here", GOOD, "Drafted."]}
ASSESSED = {"scope": "L", "amount": "F", "complexity": "E"}


def _switch_on(switch: str):
    """Tracing switched on the way calling code could do it. Loads the framework, as that code would."""
    if switch == "none":
        return contextlib.nullcontext()
    import langsmith

    if switch == "core":
        from langchain_core.tracers.context import tracing_v2_enabled

        return tracing_v2_enabled()
    if switch == "context":
        return langsmith.tracing_context(enabled=True)
    if switch == "global":
        langsmith.configure(enabled=True)
    if switch == "unguarded":
        # Take the refusal away, so the layer behind it has to hold alone.
        import tailorbird.graph

        tailorbird.graph.tracing_is_enabled = lambda: False
    return contextlib.nullcontext()


def main(switch: str, answers: str, runner: str) -> None:
    plan = parse_plan({"plan": {"schema": 3, "title": "Tea timer"}, "node": [
        {**ASSESSED, "id": "A1", "title": "Tick counter", "files": ["timer/count.py"],
         "verify": "python -m unittest", "notes": "Count ticks."}]})
    around = _switch_on(switch)
    provider = FakeProvider(ANSWERS[answers])
    before = {thread.name for thread in threading.enumerate()}
    watching[0] = True
    with tempfile.TemporaryDirectory() as folder, around as tracer:
        try:
            run = run_pipeline(plan, "A1", Path(folder) / "run1", provider,
                               CoderSettings("m", 4000, 0, 90.0), SynthSettings("m", 800, 0, 60.0),
                               runner=runner)
            outcome = "ok" if run.ok else "stopped"
        except Exception as error:  # the test reads the kind of failure
            outcome = type(error).__name__
    threads = sorted({thread.name for thread in threading.enumerate()} - before)
    watching[0] = False
    # The framework's own switch hands back its tracer, which remembers the last run it was shown.
    traced = getattr(tracer, "latest_run", None) is not None
    loaded = sum(1 for module in sys.modules if module.split(".")[0].startswith(FRAMEWORK))
    print(json.dumps({"outcome": outcome, "calls": len(provider.requests), "events": events,
                      "threads": threads, "traced": traced, "framework_modules": loaded}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
