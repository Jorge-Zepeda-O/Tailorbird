# Tailorbird

Tailorbird takes one node of a Weaver plan and has a language model draft the code for it. It then writes a summary of the result. The facts in that summary (what depends on the node, which files it shares) are computed from the plan graph, never generated.

**Status: the live provider is built, and no model has been called yet.** The whole pipeline runs on scripted answers. The live path is tested against a stub of the API only, and the first real call is still to come.

## Principles

- Every model call passes a hard spend cap that bounds tokens, thinking and time. There is no uncapped path.
- Tailorbird never runs code a model wrote. It writes the code into a fresh workspace, next to the command that checks it, for a person to read first.
- The model interprets a spec. Everything around it is deterministic.

## Setting up

Python 3.11 or newer. Tailorbird reads plans through Weaver's loader, so Weaver's source folder must be on the interpreter's path, for example through a `.pth` file in the virtual environment.

The stages are run by a plain loop. A second runner connects the same stages as a LangGraph graph; it runs only when asked for by name, and nothing of LangGraph is loaded until then. The third-party dependencies are LangGraph and the Anthropic SDK, and only one file of Tailorbird imports each. `constraints.txt` pins both and everything they bring along.

```
python -m pip install -r constraints.txt
python -m unittest discover -s tests
```

LangGraph can send each step's input and output to a tracing service when the environment switches that on. The graph runner refuses to run while it is on, and seals each run off from the code that calls it.

## Running it

```
python -m tailorbird run PLAN NODE --out DIR [--config CONFIG] [--patterns FILE]... [--allowed-handles FILE]... [--runner plain|langgraph] (--live | --fake ANSWERS.json | --dry-run)
```

**Before the first run, write a boundary list.** It is a private text file, kept outside every repository, of words that must never leave your machine: your name, handles, private project names, an employer. Write one extended regex per line; matching ignores case, and `#` lines and blank lines are skipped. For example:

```
# never sent, never drafted
jane ?doe
my-private-project
```

Name it in the config (`boundary_patterns = "~/.config/tailorbird/boundary.txt"`, or a list of paths), with `--patterns FILE` on the run line (repeatable, e.g. the target project's own list), or both: every list named is used together. A run with no list, a missing list or a list with no patterns is refused. Each request is checked before it is sent, so a prompt that carries a listed word is refused before any model is asked, and drafted files that carry one are never sent back for their summary. A summary that carries one fails the gate. Every report names the place (prompt line, file and line, or summary line) and the pattern's file and line, never the word.

The same guard refuses **cross-project handles** such as `other:D-22`, because they point into another project's private documents. That check is always on. To let a handful through, such as made-up placeholders in examples, list them one per line in a file and name it with `allowed_handles` in the config or `--allowed-handles FILE` (repeatable; the lists are used together). Without a list, no such handle is allowed. A handle is reported by its place only, never by its text.

- `--out DIR` must be a new folder outside any repository. It receives `workspace/` (the drafted files, never run), `gate.txt` (read it first) and `summary.txt`, and for a scripted run, that run's `ledger.jsonl`.
- `--config` names a TOML file with the monthly limit, the timeout ceiling, the dated prices and each stage's bounds. Without it, the run reads `~/.config/tailorbird/config.toml`, and is refused if that file is missing. A given `--config` never falls back to the default. No value inside the file has a default; `config.example.toml` holds the values chosen for the first live runs.
- `--live` asks the real model. The key is read from `TAILORBIRD_API_KEY` only. Every call passes the spend cap and is recorded in `~/.local/state/tailorbird/ledger.jsonl`, the ledger of every live run. A thinking budget other than 0 is refused: on these models, thinking counts toward `max_tokens`. `--live` cannot be combined with `--fake` or `--dry-run`.
- `--fake` gives scripted answers as a JSON list of strings. Every call still passes the spend cap, on a ledger of the run's own.
- `--dry-run` prints the first call in full and the worst-case cost, and asks nothing.
- `--runner langgraph` uses the graph runner, which refuses to run while tracing is on. The default is `plain`.

Exit codes: `0` a summary was written · `1` the run ended without one · `2` refused before any model was asked · `3` failed after a model was asked, including output that crosses the boundary.

## How it is written

Tailorbird is written by an AI coding agent and directed by its author.
