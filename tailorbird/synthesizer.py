"""The synthesizer: a model writes the summary prose; the facts beside it are computed.

The model is shown what was built and what the plan says the change affects, and
writes a short summary for the person reviewing it. It is never asked to work out
consequences. Afterwards its prose is searched for plan nodes and file names that
the facts do not contain, and each one is flagged. The facts section is put
together without any model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from weaver import Plan

from tailorbird.brief import Brief
from tailorbird.coder import CoderResult, changes
from tailorbird.consequences import Consequences
from tailorbird.gate import GateReport
from tailorbird.provider import Provider, Request, Usage

SYSTEM = """You write a short summary for the person who will review newly written files.

Say what the files do, how the review should start, and what the change affects.
Use only the facts you are given: name no file and no plan node that is not in them.
Plain prose, no headings, at most 150 words."""

# A17: names are found as runs of the characters a node id or a path is made of, so punctuation
# anywhere in a word (`A9's`, `x.py:12`, `A9—and`) ends a name instead of hiding it.
_NAME_RUN = re.compile(r"[\w./~#-]+")
_RUN_EDGES = "./-"


class SynthError(ValueError):
    """There is nothing to summarise: no model was asked."""


@dataclass(frozen=True)
class SynthSettings:
    """The model and the bounds of the call. Configuration; nothing here has a default."""

    model: str
    max_tokens: int
    thinking_budget: int
    timeout_s: float


@dataclass(frozen=True)
class Summary:
    """`unknown_names` are plan nodes and files the prose names that the facts do not."""

    node_id: str
    title: str
    prose: str
    facts_text: str
    unknown_names: tuple[str, ...]
    refused: bool
    truncated: bool
    usage: Usage

    def as_text(self) -> str:
        # A25: every line the model wrote is quoted, so prose can never pose as a FACTS or THEN VERIFY section.
        prose = ("(no summary: the model refused)" if self.refused
                 else "\n".join(f"> {line}" if line else ">" for line in self.prose.splitlines()))
        if self.truncated:
            prose += "\n(the summary was cut off at the output limit)"
        sections = [f"SUMMARY of {self.node_id}: {self.title}\n"
                    f"(written by a model; check it against the facts below)\n{prose}"]
        if self.unknown_names:
            sections.append("NAMES IN THE SUMMARY THAT ARE NOT IN THE FACTS:\n"
                            + "\n".join(f"- {name}" for name in self.unknown_names))
        sections.append("FACTS (computed from the plan and the workspace; no model wrote these)\n"
                        + self.facts_text)
        return "\n\n".join(sections) + "\n"


def synthesize(plan: Plan, brief: Brief, coded: CoderResult, gate: GateReport,
               facts: Consequences, provider: Provider, settings: SynthSettings) -> Summary:
    """Ask for the summary prose once, then check it against the facts."""
    if not coded.ok or coded.workspace is None:
        raise SynthError(f"the coder wrote nothing for {brief.id}, so there is nothing to summarise")
    facts_text = _facts_text(coded, gate, facts)
    diffs = {path: diff for path, diff in changes(brief, coded).items()
             if path in {file.path for file in brief.existing}}  # an edited file: the change, not the whole
    files = "\n\n".join(f"--- {path} (existed; what changed) ---\n{diffs[path]}" if path in diffs else
                        f"--- {path} ---\n{(coded.workspace / path).read_text(encoding='utf-8')}"
                        for path in coded.written)
    response = provider.complete(Request(
        model=settings.model, system=SYSTEM,
        prompt=f"{brief.as_text(drafting=False)}\nTHE FILES THAT WERE WRITTEN:\n{files}\n\nTHE FACTS:\n{facts_text}",
        max_tokens=settings.max_tokens, thinking_budget=settings.thinking_budget,
        timeout_s=settings.timeout_s))
    refused = response.stop_reason == "refusal"
    prose = "" if refused else response.text.strip()
    known = facts.known_names | {brief.id, *brief.files, *gate.files,
                                 *(upstream.id for upstream in brief.upstream)}
    return Summary(node_id=brief.id, title=brief.title, prose=prose, facts_text=facts_text,
                   unknown_names=_unknown_names(prose, known, plan), refused=refused,
                   truncated=response.stop_reason == "max_tokens", usage=response.usage)


def _facts_text(coded: CoderResult, gate: GateReport, facts: Consequences) -> str:
    written = "WRITTEN:\n" + "\n".join(f"- {path}" for path in coded.written)
    # A25: without the workspace line, which names a local path (the home folder, the folder layout) that
    # has no business in a request, and which the up-front boundary check could not see.
    return "\n\n".join([written, gate.as_text(local=False).strip(), facts.as_text().strip()]) + "\n"


def _unknown_names(prose: str, known: frozenset[str], plan: Plan) -> tuple[str, ...]:
    """Words that look like a plan node or a file, and are not among the known names.

    A word looks like a node when it is one of the plan's ids or is built like them
    (`A9` beside `A1`). It looks like a file when it is one of the plan's files or
    ends the way they do (`.py`). In order of first appearance, each once.
    """
    ids = {node.id for node in plan.nodes}
    id_shapes = {_shape(node_id) for node_id in ids}
    plan_files = {file for node in plan.nodes for file in node.files}
    endings = {"." + file.rsplit(".", 1)[1] for file in plan_files | known if "." in file}
    def looks_like_a_file(word: str) -> bool:
        return word in plan_files or any(word.endswith(ending) for ending in endings)

    found: dict[str, None] = {}
    for run in _NAME_RUN.findall(prose):
        name = run.split("#")[0].strip(_RUN_EDGES)  # `x.py#L3` names x.py
        # A path is one name; anything else joined by slashes (`A9/B7`) is several.
        for word in [name] if looks_like_a_file(name) else name.split("/"):
            looks_like_a_node = word in ids or _shape(word) in id_shapes
            if word and word not in known and (looks_like_a_node or looks_like_a_file(word)):
                found[word] = None
    return tuple(found)


def _shape(word: str) -> str:
    """`A12` and `B7` both become `U9`: runs of capitals, small letters and digits."""
    classes = "".join("U" if c.isupper() else "l" if c.islower() else "9" if c.isdigit() else c
                      for c in word)
    return re.sub(r"(.)\1+", r"\1", classes)
