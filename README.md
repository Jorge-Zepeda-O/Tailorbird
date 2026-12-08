# Tailorbird

Tailorbird takes one node of a Weaver plan and has a language model draft the code for it. It then writes a summary of the result. The facts in that summary (what depends on the node, which files it shares) are computed from the plan graph, never generated.

**Status: a skeleton.** Nothing below the package and its tests exists yet.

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

## How it is written

Tailorbird is written by an AI coding agent and directed by its author.
