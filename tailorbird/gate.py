"""The manual gate: say how to verify a node, list what to read, and run nothing.

Nothing a model wrote is started, loaded or even opened here. The gate names the
files in the workspace, repeats the check the plan gives for the node, and reports
what Weaver's own checks say about the plan. A person reads the code, then decides
whether to run that check.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from weaver import Plan
from weaver.checks import findings
from weaver.model import acknowledgement_report, overlaps

from tailorbird.brief import Existing


class GateError(ValueError):
    """There is nothing here the gate can report on."""


@dataclass(frozen=True)
class GateReport:
    """`plan_problems` are what a strict Weaver build fails on; `plan_notes` are the rest."""

    node_id: str
    workspace: Path
    verify: str
    files: tuple[str, ...]
    links: tuple[str, ...]
    plan_problems: tuple[str, ...]
    plan_notes: tuple[str, ...]
    edited: tuple[Existing, ...] = ()  # the versions the edits were made against

    def as_text(self, *, local: bool = True) -> str:
        """`local=False` leaves out the workspace's path, for text that goes to a model."""
        verify = self.verify or (f"(the plan names no check for {self.node_id}: "
                                 f"decide one before running anything)")
        count = len(self.plan_problems)
        checks = "clean" if not count else f"{count} problem{'s' * (count != 1)}\n" + _bullets(self.plan_problems)
        sections = [f"GATE (manual) for {self.node_id}: nothing in the workspace has been run."]
        if local:
            sections.append(f"WORKSPACE: {self.workspace}")
        sections.append("READ FIRST:\n" + (_bullets(self.files) or "(the workspace holds no files)"))
        if self.edited and local:
            sections.append("EDITED (changes.diff shows what changed), each made against this version:\n"
                            + _bullets(tuple(f"{file.path} (sha256 {file.sha256})" for file in self.edited))
                            + "\n(Compare with `sha256sum` on your own copy before you merge: another hash means "
                              "the file has changed since.)")
        if self.links:
            sections.append("LINKS (not followed; look before trusting):\n" + _bullets(self.links))
        # A25: the command is the plan's, and running it runs the drafted tests too.
        sections += [f"THEN VERIFY: {verify}\n"
                     f"(This command comes from the plan, not from Tailorbird: read it before you run it. Running "
                     f"it runs the drafted tests, so run it in a shell that does not hold the API key.)",
                     f"PLAN CHECKS: {checks}"]
        if self.plan_notes:
            sections.append("PLAN NOTES:\n" + _bullets(self.plan_notes))
        return "\n\n".join(sections) + "\n"


def manual_gate(plan: Plan, node_id: str, workspace: Path, edited: tuple[Existing, ...] = ()) -> GateReport:
    """Report on one node's workspace without touching what is inside the files."""
    try:
        node = plan.node(node_id)
    except KeyError:
        raise GateError(f"no node {node_id!r} in plan {plan.title!r}") from None
    workspace = Path(workspace)
    if not workspace.is_dir():
        raise GateError(f"workspace {workspace} is not a folder")
    files, links = _names(workspace)
    problems, notes = plan_checks(plan)
    return GateReport(node_id=node.id, workspace=workspace, verify=node.verify.strip(),
                      files=files, links=links, plan_problems=problems, plan_notes=notes, edited=edited)


def _names(workspace: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The names of the files and of the links, by walking folders only."""
    files: list[str] = []
    links: list[str] = []
    for folder, folder_names, file_names in os.walk(workspace, followlinks=False):
        for name in [*folder_names, *file_names]:
            full = os.path.join(folder, name)
            relative = os.path.relpath(full, workspace)
            if os.path.islink(full):
                links.append(relative)
            elif name in file_names:
                files.append(relative)
    return tuple(sorted(files)), tuple(sorted(links))


def plan_checks(plan: Plan) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Weaver's own verdict on the plan, split the way its strict build splits it.

    Plan-only, so it can be known before any run: the boundary check reads it up front (A20).
    """
    problems: list[str] = []
    notes: list[str] = []
    for overlap in overlaps(plan):
        if overlap.acknowledged:
            notes.append(f"overlap (acknowledged): {overlap.describe(plan)}")
        else:
            problems.append(f"overlap: {overlap.describe(plan)}")
    stale, _ = acknowledgement_report(plan)
    for entry in sorted({s.entry for s in stale}):
        described = "; ".join(s.describe() for s in stale if s.entry == entry)
        problems.append(f"stale acknowledgement: {described}")
    for finding in findings(plan):
        (problems if finding.strict else notes).append(finding.describe())
    return tuple(problems), tuple(notes)


def _bullets(items: tuple[str, ...]) -> str:
    return "\n".join(f"- {item}" for item in items)
