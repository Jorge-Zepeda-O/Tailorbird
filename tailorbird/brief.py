"""The node brief: one node's spec, gathered from a Weaver plan.

Pure and deterministic. No model is involved: the brief is what a model is later
asked to interpret, so everything in it comes straight from the plan.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from weaver import Node, Plan


class BriefError(ValueError):
    """The plan cannot yield a brief for the node that was asked for."""


@dataclass(frozen=True)
class Upstream:
    """A direct dependency: something the node may build on."""

    id: str
    title: str
    seam: str
    status: str
    files: tuple[str, ...]

    def as_line(self) -> str:
        files = ", ".join(self.files) if self.files else "none declared"
        return f"- {self.id} [{self.seam}, {self.status}] {self.title} (files: {files})"


@dataclass(frozen=True)
class Interface:
    """The interface of one file the node builds on. Shown to the model, never written."""

    path: str
    text: str


@dataclass(frozen=True)
class Existing:
    """One of the node's own files as it is now: whole, with its own line endings."""

    path: str
    text: str

    @property
    def size(self) -> int:
        """In bytes, as on disk."""
        return len(self.text.encode("utf-8"))

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @property
    def blank(self) -> bool:
        """Nothing in it that an edit could find, so it is written whole."""
        return not self.text.strip()

    def as_line(self) -> str:
        return f"- {self.path} ({self.size} bytes)"


@dataclass(frozen=True)
class Earlier:
    """An earlier try at the node that asked: never shown without its questions and the feedback given."""

    questions: str
    files: tuple[Interface, ...]
    feedback: str = ""

    def as_text(self) -> str:
        sections = ["EARLIER TRY at this node, a guess made before its questions were answered. It is not part of "
                    "the spec: where the two differ, the SPEC is right. Keep nothing only because it is here.",
                    f"WHAT IT ASKED:\n{self.questions}"]
        if self.feedback:
            sections.append(f"FEEDBACK on that try:\n{self.feedback}")
        if self.files:
            sections.append("WHAT IT WROTE:\n\n" + "\n\n".join(f"--- {f.path} ---\n{f.text}" for f in self.files))
        return "\n\n".join(sections)


@dataclass(frozen=True)
class Brief:
    plan_title: str
    plan_goal: str
    id: str
    title: str
    kind: str
    notes: str
    verify: str
    files: tuple[str, ...]
    decisions: tuple[str, ...]
    upstream: tuple[Upstream, ...]
    interfaces: tuple[Interface, ...] = ()  # only with a source; see tailorbird.interfaces
    not_shown: tuple[str, ...] = ()  # headers the shown ones include, but no upstream node lists
    earlier: Earlier | None = None  # only when asked for; see tailorbird.earlier
    existing: tuple[Existing, ...] = ()  # of `files`, those already in the source: an edit

    @property
    def gaps(self) -> tuple[str, ...]:
        """What the node leaves unsaid. Reported for later stages; never filled in."""
        present = {"notes": self.notes, "verify": self.verify, "files": self.files}
        return tuple(f"no {name}" for name, value in present.items() if not value)

    def as_text(self, *, drafting: bool = True) -> str:
        """The brief as plain text, the same for the same plan every time.

        `drafting=False` leaves out what only the drafting model needs: the old files and an earlier try.

        Decision handles are left out: they point into documents the reader of this
        text cannot open.
        """
        header = [f"PLAN: {self.plan_title}"]
        if self.plan_goal:
            header.append(f"GOAL: {self.plan_goal}")
        sections = [
            "\n".join(header),
            f"NODE {self.id} ({self.kind}): {self.title}",
            "SPEC:\n" + (self.notes or "(none given)"),
            "FILES TO WRITE:\n" + (_bullets(self.files) or "(none declared)"),
            f"VERIFY: {self.verify or '(none given)'}",
            "BUILDS ON:\n" + ("\n".join(u.as_line() for u in self.upstream) or "(nothing)"),
        ]
        if self.interfaces:
            sections.append("INTERFACES of the files above, taken from the source (read-only: "
                            "use them, do not rewrite these files):\n\n"
                            + "\n\n".join(f"--- {i.path} ---\n{i.text}" for i in self.interfaces))
        if self.not_shown:
            sections.append(f"INCLUDED BUT NOT SHOWN: {', '.join(self.not_shown)}\n"
                            "(do not guess what these declare)")
        if self.existing and drafting:
            sections.append("THESE FILES TO WRITE EXIST ALREADY, each shown whole as it is now (change what the "
                            "spec asks for and keep the rest):\n\n"
                            + "\n\n".join(f"--- {f.path} ---\n" + f.text.replace("\r\n", "\n")
                                          for f in self.existing))
        if self.earlier and drafting:
            sections.append(self.earlier.as_text())
        return "\n\n".join(sections) + "\n"


def build_brief(plan: Plan, node_id: str) -> Brief:
    """Gather the brief for one node of an already loaded plan."""
    node = _find(plan, node_id)
    if node.kind == "release":
        raise BriefError(f"node {node_id!r} is a release: it marks a version and has nothing to draft")
    held_by = _blocked(plan, node)
    if held_by:
        raise BriefError(f"node {node_id!r} waits for an answer; blocked in the plan: "
                         + ", ".join(f"{other.id} ({other.title})" for other in held_by))
    return Brief(
        plan_title=plan.title,
        plan_goal=plan.goal,
        id=node.id,
        title=node.title,
        kind=node.kind,
        notes=node.notes.strip(),
        verify=node.verify.strip(),
        files=node.files,
        decisions=node.decisions,
        upstream=tuple(_upstream(plan.node(dep.id), dep.seam) for dep in node.deps),
    )


def _find(plan: Plan, node_id: str) -> Node:
    try:
        return plan.node(node_id)
    except KeyError:
        known = ", ".join(n.id for n in plan.nodes)
        raise BriefError(f"no node {node_id!r} in plan {plan.title!r} (it has: {known})") from None


def _blocked(plan: Plan, node: Node) -> tuple[Node, ...]:
    """The node itself and everything it builds on, near or far and over both seams, where `blocked`."""
    upstream, pending = {node.id}, [node]
    while pending:
        new = {dep.id for dep in pending.pop().deps} - upstream
        upstream |= new
        pending += [plan.node(other) for other in new]
    return tuple(n for n in plan.nodes if n.id in upstream and n.status == "blocked")


def _upstream(node: Node, seam: str) -> Upstream:
    return Upstream(id=node.id, title=node.title, seam=seam, status=node.status, files=node.files)


def _bullets(items: tuple[str, ...]) -> str:
    return "\n".join(f"- {item}" for item in items)
