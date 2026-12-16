# Tailorbird

**Version 0.1 — a prototype, run locally.**

Tailorbird takes one node of a [Weaver](https://github.com/Jorge-Zepeda-O/Weaver) plan and has a language model draft the code for it. Then it writes you a summary of what was built and what the change touches. The model only interprets the node's spec: everything around it is plain, deterministic code, and the facts in the summary (what depends on the node, which files it shares with other work) are computed from the plan graph, never generated.

A run leaves you three things to read:

| File | What it is |
|---|---|
| `gate.txt` | Read this first: the command that checks the drafted code, for you to run once you have read the code. |
| `workspace/` | The drafted files. Tailorbird never runs them. |
| `summary.txt` | What was built, and what depends on it, straight from the plan. |

## What it has done so far

Its first real job was a node of Weaver's own plan: a small statistics module, with its tests. Claude Haiku drafted it from a brief of about 3,000 tokens, in two calls, for under a cent, and the draft's tests pass.

To see how good the draft was, 17 bugs were planted in it one at a time, and its own tests had to catch them. They caught 12. A larger model, working inside the whole repository, built the same module and its tests caught 15 of the same 17. The biggest gap came from context rather than the model: the brief had shortened a vocabulary the module needed. Now the brief shows constants whole up to 1,024 characters.

That's one node, so it's a first data point, not a benchmark.

## The promises it keeps

- **Every model call passes a hard spend cap** that bounds tokens, thinking and time. There is no uncapped path, and nothing retries on its own.
- **It never runs code a model wrote.** The code lands in a fresh workspace for a person to read first.
- **Private words stay on your machine.** Every request is checked against your list before it is sent, and every draft and summary on the way back.

## Setting up

**Requirements**

- **Python 3.11 or newer.**
- **Weaver's source folder on the interpreter's path.** Tailorbird reads plans through Weaver's loader; a `.pth` file in the virtual environment does it.
- **The Anthropic SDK and LangGraph,** at the exact versions in `constraints.txt`. (Constraints rather than requirements: it pins both, and everything they bring along.)
- **A boundary list.** Without one, Tailorbird won't run (see below).
- **An Anthropic API key** in `TAILORBIRD_API_KEY`, for live runs only.

Tested with Python 3.12, the Anthropic SDK 2.20.0 and LangGraph 1.2.25.

```sh
python -m pip install -r constraints.txt
python -m unittest discover -s tests
```

Only one file of Tailorbird imports each dependency. The stages run in a plain loop by default; LangGraph is a second runner that you ask for by name, and nothing of it is loaded until then.

**The boundary list.** It's a private text file, kept outside every repository, of words that must never leave your machine: your name, handles, private project names, an employer. One extended regex per line; matching ignores case, and `#` lines and blank lines are skipped:

```
# never sent, never drafted
jane ?doe
my-private-project
```

Tailorbird is privacy-focused: **a run with no list, a missing list or an empty one is refused.** Name the list in the config (`boundary_patterns`), with `--patterns FILE` on the run line, or both - all patterns found in any of them will be applied.

## Running it

```sh
python -m tailorbird run plan.toml A3 --out ~/runs/a3 --dry-run
python -m tailorbird run plan.toml A3 --out ~/runs/a3 --live
```

Start with `--dry-run`: it prints the first call in full and its worst-case cost, and asks nothing. `--live` asks the real model. `--fake ANSWERS.json` runs the whole pipeline on scripted answers instead, at no cost.

Exit codes: `0` a summary was written · `1` the run ended without one · `2` refused before any model was asked · `3` failed after a model was asked, including output that crosses the boundary.

**Options**

| Option | What it does |
|---|---|
| `--out DIR` | Required. A new folder, outside any repository, for the run's output. |
| `--config FILE` | The monthly limit, the timeout ceiling, the dated prices and each stage's bounds. Defaults to `~/.config/tailorbird/config.toml`, and a run without a config is refused. No value in it has a default; `config.example.toml` holds the ones chosen for the first live runs. |
| `--source DIR` | A copy of the repository the plan describes. The interfaces of the files the node builds on are read from it and shown to the model, read-only. |
| `--patterns FILE` | A boundary list, on top of any the config names. Repeatable: every list named is used together. |
| `--allowed-handles FILE` | Cross-project handles such as `other:D-22` are refused, since they point into another project's private documents. List the few that may pass, one per line. Repeatable, and joined with the config's `allowed_handles`. |
| `--runner plain\|langgraph` | `plain` by default. The LangGraph runner refuses to run while its tracing is switched on, since tracing would send each step to an outside service. |

**About the key and the money.** `--live` reads the key from `TAILORBIRD_API_KEY` only, never from the provider's standard variable, so no other tool on your machine can spend it by accident. Every live call is recorded in `~/.local/state/tailorbird/ledger.jsonl`, and the cap refuses any call whose worst case would go over the month's limit. A thinking budget other than 0 is refused, because on these models thinking already counts toward `max_tokens`.

**About the boundary check.** Before anything is sent, everything the run could send is checked: the brief, the facts computed from the plan, and the plan's own checks. A word split across two lines is caught too. A draft that carries a listed word is never sent back for its summary, and a summary that carries one fails the gate. Reports name the place and the pattern's line, never the word itself.

## How it's tested

There are 365 tests, and none of them call a model: the live provider is tested against a stub of the API. Each part's tests went through mutation testing, where plausible bugs are planted one at a time to check that the tests catch them. Before this release the whole suite was attacked again on purpose, asking what code could pass every test and still be wrong. Every gap that turned up got a test that is shown to catch it.

## How it's written

Tailorbird is written by an AI coding agent and directed by its author.

## Liability
Tailorbird is provided as is, without warranty of any kind. It drafts code based on your plans; what you run is your choice and your responsibility, as is what your API key spends.

## Copyright

Copyright © 2026 Jorge Zepeda O.. All rights reserved.

The source is published for reading. No licence is granted to use, copy, modify or distribute it.