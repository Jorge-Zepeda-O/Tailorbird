"""The report of a run that asked: the model's questions, and what waits for the answer.

Pure and deterministic. The questions and the attempt are the model's; which nodes
are held is computed from the plan's graph, and the model has no say in it.
"""

from __future__ import annotations

from weaver import Plan

from tailorbird.coder import CoderResult, Question
from tailorbird.consequences import Consequences


def questions_text(plan: Plan, facts: Consequences, coded: CoderResult) -> str:
    """What a person reads after an ask. The model's text is kept on one line per item, so none of it
    can start a line and pass for a heading."""
    held = {dependent.id for dependent in facts.dependents}
    free = [node for node in plan.nodes if node.status != "done" and node.id not in held | {facts.id}]
    sections = [
        f"{facts.id} ASKED: {facts.title}\n"
        f"(The questions and the attempt are the model's. HELD and NOT AFFECTED are computed from the plan.)",
        *(_question(number, question, coded.attempted) for number, question in enumerate(coded.questions, start=1)),
        _attempt(coded.attempted),
        _section(f"HELD until {facts.id} is answered", (d.as_line() for d in facts.dependents)),
        _section("NOT AFFECTED, and free to go on", (f"- {n.id} [{n.status}] {n.title}" for n in free)),
        f"NEXT: write the answer into the notes of {facts.id} in the plan, so that the spec says it from now on, "
        f"then run {facts.id} again. Until then, set its status to `blocked`. To show the next run this try as well, "
        f"add `--after` and this folder; feedback on it goes between the questions above, or into feedback.txt here.",
    ]
    return "\n\n".join(sections) + "\n"


def _question(number: int, question: Question, attempted: tuple[str, ...]) -> str:
    files = ", ".join(path if path in attempted else f"{path} (not in the attempt)" for path in question.files)
    readings = "\n".join(f"- {reading}" for reading in question.readings)
    return (f"QUESTION {number}: {question.spec}\nCOULD MEAN:\n{readings}\n"
            f"TAKEN FOR NOW: {question.taken}\nRESTS ON IT: {files}")


def _attempt(attempted: tuple[str, ...]) -> str:
    if not attempted:
        return "ATTEMPT: none, the answer held questions only"
    return ("ATTEMPT: a guess, kept in attempt/ to show what the model had in mind. It is not a draft: "
            "do not merge it.\n" + "\n".join(f"- {path}" for path in attempted))


def _section(heading: str, lines) -> str:
    return f"{heading}:\n" + ("\n".join(lines) or "(none)")
