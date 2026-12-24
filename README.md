# Tailorbird

**Version 0.3 — a prototype, run locally. New: it can ask instead of guessing, and it can edit files that already exist.**

Tailorbird takes one node of a [Weaver](https://github.com/Jorge-Zepeda-O/Weaver) plan and has a language model draft the code for it. Then it writes you a summary of what was built and what the change touches. The model only interprets the node's spec: everything around it is plain, deterministic code, and the facts in the summary (what depends on the node, which files it shares with other work) are computed from the plan graph, never generated.

A run leaves you these to read:

| File | What it is |
|---|---|
| `gate.txt` | Read this first: the command that checks the drafted code, for you to run once you have read the code, and whether the drafts hold any text that doesn't show as itself. |
| `workspace/` | The drafted files. Tailorbird never runs them. |
| `summary.txt` | What was built, and what depends on it, straight from the plan. |
| `changes.diff` | Only when the node changes files that already exist: what changed, ready for `git apply`. |

## What it has done so far

Its first real job was a node of Weaver's own plan: a small statistics module, with its tests. Claude Haiku drafted it from a brief of about 3,000 tokens, in two calls, for under a cent, and the draft's tests pass.

To see how good the draft was, 17 bugs were planted in it one at a time, and its own tests had to catch them. They caught 12. A larger model, working inside the whole repository, built the same module and its tests caught 15 of the same 17. The biggest gap came from context rather than the model: the brief had shortened a vocabulary the module needed. Now the brief shows constants whole up to 1,024 characters.

Its second job was in C++: a rolling average over the last few sensor readings, on a small made-up project. This time everything that would judge the draft was written before the draft existed: a test of the spec, and 17 planted bugs of a different kind. Haiku took two calls and about half a cent. The code passed both its own test and the prepared one, and its test caught all 17 bugs. Its rounding was then checked over some 226,000 averages, and every one was right.

Don't compare 17 with 12, though: the bugs were different, and the second spec spelled out nearly every rule. That's also the best tip so far. **The more exact the node, the better the draft.** Tailorbird is built for small, very specific pieces of work, and a node that leaves things open is better settled in the plan first.

Its third job was a whole small project, again in C++: twelve plain parts, with specs that gave the exact class. All twelve compiled on the first try, and none of their logic had to be corrected. The drafted tests were another matter. When 67 bugs were planted in some of those parts, **27 got past the tests that came with them.** Some tests checked a different rule than the one they named, some limits were tried on one side only, and a few checks could not fail at all. A thirteenth part, written against hardware libraries, never got an answer: the model spent its whole output limit on thinking, four times over.

**So read the drafted tests more critically than the code.** A passing test shows that the draft agrees with itself, not that it does what your spec says. Before you rely on one, break the code on purpose and see whether the test notices.

The two new abilities had a first check each:

- **Asking.** Three small specs, five runs each. With the clear one it never asked. With the one that contradicted itself, and the one with a gap, it asked every time, always about the right thing.
- **Editing.** One small change to the rolling average, in three existing files. The edits fitted on the first try, removed nothing, and passed a test written beforehand. The draft's own test caught all 13 planted bugs.

These are small samples on short specs, not a benchmark.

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
- **CMake and g++,** only for the two tests that build real C++. Without them, those tests are skipped and say so.

Install these into a virtual environment, and use that environment's Python wherever `python` appears below.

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
python -m tailorbird init-ledger    # once, before the first live run
TAILORBIRD_API_KEY=… python -m tailorbird run plan.toml A3 --out ~/runs/a3 --live
```

Start with `--dry-run`: it prints the first call in full and its worst-case cost, and asks nothing. `--live` asks the real model. `--fake ANSWERS.json` runs the whole pipeline on scripted answers instead, at no cost.

Exit codes: `0` a summary was written · `1` the run ended without one · `2` refused before any model was asked · `3` failed after a model was asked, including output that crosses the boundary · `4` the model asked a question.

**Options**

| Option | What it does |
|---|---|
| `--out DIR` | Required. A new folder, outside any repository, for the run's output. |
| `--config FILE` | The monthly limit, the timeout ceiling, the dated prices and each stage's bounds. Defaults to `~/.config/tailorbird/config.toml`, and a run without a config is refused. No value in it has a default; `config.example.toml` holds the ones chosen for the first live runs. |
| `--source DIR` | A copy of the repository the plan describes. The interfaces of the files the node builds on are read from it and shown to the model, read-only. For Python that is the signatures, fields and constants; a C or C++ header is shown whole, comments included, and a project header it includes that isn't shown is named. |
| `--send-files` | Agrees to send the node's own files that already exist in `--source` to the model whole, bodies included. Without it, such a run stops before any call and names each file and its size. |
| `--after RUN` | The output folder of an earlier run of the same node that asked. Its questions, its attempt and your feedback go into the brief, marked as a guess. |
| `--patterns FILE` | A boundary list, on top of any the config names. Repeatable: every list named is used together. |
| `--allowed-handles FILE` | Cross-project handles such as `other:D-22` are refused, since they point into another project's private documents. List the few that may pass, one per line. Repeatable, and joined with the config's `allowed_handles`. |
| `--runner plain\|langgraph` | `plain` by default. The LangGraph runner refuses to run while its tracing is switched on, since tracing would send each step to an outside service. |

**When the spec can be read two ways.** The model may ask instead of guessing: up to three questions, each with the possible readings, the one it took for now, and the files that rest on it. You get `questions.txt`, and its best attempt in `attempt/`, never in `workspace/`, because it's a guess and not a draft. `questions.txt` also lists which nodes have to wait for your answer and which can go on, computed from the plan. To answer:

1. Write the answer into the node's notes in the plan, so the spec says it from now on.
2. Until you have one, set the node's status to `blocked`. Tailorbird then refuses that node and everything that builds on it.
3. Run the node again. If the attempt was worth keeping in mind, add `--after` with the earlier run's folder. Your feedback comes along too: write it between the questions, or in a `feedback.txt` beside them.

**When the node changes files that already exist.** Point `--source` at a copy of the repository. If one of the node's own files is in it, the run is an edit, and three things are different:

1. **The model gets that file whole, not just its interface.** So the run stops first and names each file and its size; `--send-files` says yes. `--dry-run` shows everything that would go out. This works with the plain runner only, never through LangGraph.
2. **It answers with small edits instead of whole files.** The text of each edit has to match exactly one place in the file, and if any edit fails, nothing is written. Your line endings stay as they are.
3. **Your copy is never touched.** The finished files land in `workspace/`, and `changes.diff` holds only what changed. Read that, then apply it with `git apply`. `gate.txt` lists the hash of each file the edits were made against, so you can tell whether yours has changed since.

A file that is to be drafted from nothing has to be missing from the source copy.

**About C and C++ projects.** A header already is an interface, so the model gets to read it as you wrote it. A `.cpp` file is only named, unless the node changes it. A new source has to reach the build as well: either the node lists `CMakeLists.txt` among its files and edits it, or you let the build find new files itself, with `file(GLOB … CONFIGURE_DEPENDS)`. In an ESP-IDF component, use `SRC_DIRS` and run `idf.py reconfigure` after adding a file: without it, the build quietly leaves the new file out. Listing planned files ahead of time doesn't work, because CMake refuses a listed source that doesn't exist yet. Headers from outside the project, such as a vendor's, aren't shown, so put those calls behind a small header of your own that later nodes build on.

**About the key and the money.** `--live` reads the key from `TAILORBIRD_API_KEY` only, never from the provider's standard variable, so no other tool on your machine can spend it by accident. Set it for the command alone, as above, rather than exporting it: the check command in `gate.txt` runs the drafted tests, and anything running in a shell that holds the key can read it. Every live call is recorded in `~/.local/state/tailorbird/ledger.jsonl`, and the cap refuses any call whose worst case would go over the month's limit. `init-ledger` creates that ledger once; a live run never does, so a ledger that was deleted or lost can't quietly start the month again at zero. A thinking budget other than 0 is refused, because on these models thinking already counts toward `max_tokens`.

**About the boundary check.** Before anything is sent, everything the run could send is checked: the brief, the facts computed from the plan, and the plan's own checks. Your run folder's path is never sent at all. A word is caught as a reader would read it: split across two lines, in other Unicode forms, with invisible characters inside it, or with a different dash. A draft that carries a listed word is never sent back for its summary, and a summary that carries one fails the gate. Reports name the place and the pattern's line, never the word itself. A pattern line that starts or ends with a space is refused, since nobody would see that space being required.

**About reading the drafts.** The gate fails when a draft or the summary holds characters that don't show as themselves: bidi controls (the "Trojan Source" trick), terminal escapes, a bare carriage return, zero-width characters. Each is named by file, line and code point, because what you read has to be what runs. The summary's prose is quoted line by line, so it can't pose as one of the computed sections, and `gate.txt` reminds you that the check command comes from the plan: read it before you run it.

## How it's tested

There are 506 tests, and none of them call a model: the live provider is tested against a stub of the API. Each part's tests went through mutation testing, where plausible bugs are planted one at a time to check that the tests catch them. Before v0.1.0 the whole suite was attacked again on purpose, asking what code could pass every test and still be wrong. Every gap that turned up got a test that is shown to catch it.

Version 0.1.1 is the day-0 patch from a break-in attempt: a fresh reviewer fed it hostile plans, configs and model answers, looking for input that defeats the spend cap, the boundary check or the gate while every test still passes. Nothing broke outright. Four promises turned out weaker than stated, and they are fixed now: hidden text in drafts, a listed word in another form, a lost ledger, and the run folder's path in requests. Each fix has a test that is shown to catch the bug it closes.

Version 0.2.0 adds C++. One test takes a scripted draft all the way: into a project that is already built, through CMake and g++, to a passing test. Another makes sure that a draft with a wrong signature doesn't build.

Version 0.3.0 adds questions and edits. The diff of an edit run is applied with both `git apply` and `patch`, and has to give the finished files byte for byte.

## How it's written

Tailorbird is written by an AI coding agent and directed by its author.

## Liability
Tailorbird is provided as is, without warranty of any kind. It drafts code based on your plans; what you run is your choice and your responsibility, as is what your API key spends.

## Copyright

Copyright © 2026 Jorge Zepeda O.. All rights reserved.

The source is published for reading. No licence is granted to use, copy, modify or distribute it.