# Tailorbird

Tailorbird takes one node of a Weaver plan and has a language model draft the code for it. It then writes a summary of the result. The facts in that summary (what depends on the node, which files it shares) are computed from the plan graph, never generated.

**Status: the whole pipeline runs on scripted answers.** No live model provider exists yet, so no model has been called.

## Principles

- Every model call passes a hard spend cap that bounds tokens, thinking and time. There is no uncapped path.
- Tailorbird never runs code a model wrote. It writes the code into a fresh workspace, next to the command that checks it, for a person to read first.
- The model interprets a spec. Everything around it is deterministic.

## Setting up

Python 3.11 or newer. Tailorbird reads plans through Weaver's loader, so Weaver's source folder must be on the interpreter's path, for example through a `.pth` file in the virtual environment.

The stages are run by a plain loop. A second runner connects the same stages as a LangGraph graph; it runs only when asked for by name, and nothing of LangGraph is loaded until then. LangGraph is the only third-party dependency; `constraints.txt` pins it and everything it brings along.

```
python -m pip install -r constraints.txt
python -m unittest discover -s tests
```

LangGraph can send each step's input and output to a tracing service when the environment switches that on. The graph runner refuses to run while it is on, and seals each run off from the code that calls it.

## Running it

```
python -m tailorbird run PLAN NODE --out DIR [--config CONFIG] [--runner plain|langgraph] (--fake ANSWERS.json | --dry-run)
```

- `--out DIR` must be a new folder outside any repository. It receives `workspace/` (the drafted files, never run), `gate.txt` (read it first), `summary.txt` and `ledger.jsonl`.
- `--config` names a TOML file with the monthly limit, the timeout ceiling, the dated prices and each stage's bounds. Without it, the run reads `~/.config/tailorbird/config.toml`, and is refused if that file is missing. A given `--config` never falls back to the default. No value inside the file has a default; `config.example.toml` shows the shape and is refused until it is completed.
- `--fake` gives scripted answers as a JSON list of strings. Until a live provider exists, a run needs them. Every call still passes the spend cap, on a ledger of the run's own.
- `--dry-run` prints the first call in full and the worst-case cost, and asks nothing.
- `--runner langgraph` uses the graph runner, which refuses to run while tracing is on. The default is `plain`.

Exit codes: `0` a summary was written · `1` the run ended without one · `2` refused before any model was asked · `3` failed after a model was asked.

## How it is written

Tailorbird is written by an AI coding agent and directed by its author.
