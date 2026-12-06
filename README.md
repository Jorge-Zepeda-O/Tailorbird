# Tailorbird

Tailorbird takes one node of a Weaver plan and has a language model draft the code for it. It then writes a summary of the result. The facts in that summary (what depends on the node, which files it shares) are computed from the plan graph, never generated.

**Status: a skeleton.** Nothing below the package and its tests exists yet.

## Principles

- Every model call passes a hard spend cap that bounds tokens, thinking and time. There is no uncapped path.
- Tailorbird never runs code a model wrote. It writes the code into a fresh workspace, next to the command that checks it, for a person to read first.
- The model interprets a spec. Everything around it is deterministic.

## Setting up

Python 3.11 or newer. Tailorbird reads plans through Weaver's loader, so Weaver's source folder must be on the interpreter's path, for example through a `.pth` file in the virtual environment.

```
python -m unittest discover -s tests
```

## How it is written

Tailorbird is written by an AI coding agent and directed by its author.
