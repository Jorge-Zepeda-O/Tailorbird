"""Consequences: what a change to one node affects, computed from the plan's graph.

Pure and deterministic. No model is involved: a later stage may phrase these facts,
but it is never asked to find them, and `known_names` lets its prose be checked
against them.
"""

from __future__ import annotations

from dataclasses import dataclass

from weaver import Node, Plan
from weaver.model import overlaps


class ConsequencesError(ValueError):
    """The plan cannot yield consequences for the node that was asked for."""


@dataclass(frozen=True)
class Dependent:
    """A node downstream of the changed one.

    `link` is the seam of a direct dependency ("build" or "runtime"), or "indirect"
    when the node is only reached through others.
    """

    id: str
    title: str
    kind: str
    status: str
    link: str

    def as_line(self) -> str:
        return f"- {self.id} [{self.link}, {self.kind}, {self.status}] {self.title}"


@dataclass(frozen=True)
class SharedFile:
    """A file the changed node declares that another node declares too.

    `state` is one of: "open" (nothing orders the two nodes), "acknowledged" (the plan
    accepts the overlap, for `reason`), "sequenced" (same group, or one depends on the
    other), "history" (both already landed).
    """

    file: str
    other: str
    other_title: str
    state: str
    reason: str = ""

    def as_line(self) -> str:
        state = f"{self.state}: {self.reason}" if self.reason else self.state
        return f"- {self.file}: also touched by {self.other} ({self.other_title}), {state}"


@dataclass(frozen=True)
class Consequences:
    id: str
    title: str
    files: tuple[str, ...]
    dependents: tuple[Dependent, ...]
    shared_files: tuple[SharedFile, ...]

    @property
    def runtime_consumers(self) -> tuple[Dependent, ...]:
        """Nodes that use this node's output while they run."""
        return tuple(d for d in self.dependents if d.link == "runtime")

    @property
    def waiting_releases(self) -> tuple[Dependent, ...]:
        """Unfinished releases that cannot ship before this node is right."""
        return tuple(d for d in self.dependents if d.kind == "release" and d.status != "done")

    @property
    def known_names(self) -> frozenset[str]:
        """Every node id and file path these facts mention, and nothing else."""
        return frozenset({self.id, *self.files,
                          *(d.id for d in self.dependents),
                          *(s.other for s in self.shared_files)})

    def as_text(self) -> str:
        """The facts as plain text, the same for the same plan every time."""
        sections = [
            f"CONSEQUENCES OF CHANGING {self.id}: {self.title}",
            _section("DEPENDENTS", (d.as_line() for d in self.dependents)),
            _section("RUNTIME CONSUMERS", (f"- {d.id} {d.title}" for d in self.runtime_consumers)),
            _section("SHARED FILES", (s.as_line() for s in self.shared_files)),
            _section("RELEASES WAITING", (f"- {d.id} {d.title}" for d in self.waiting_releases)),
        ]
        return "\n\n".join(sections) + "\n"


def compute_consequences(plan: Plan, node_id: str) -> Consequences:
    """Compute what a change to one node of an already loaded plan affects."""
    node = _find(plan, node_id)
    downstream = _reachable(node.id, _direct_dependents(plan))
    return Consequences(
        id=node.id,
        title=node.title,
        files=node.files,
        dependents=tuple(_dependent(other, node) for other in plan.nodes if other.id in downstream),
        shared_files=_shared_files(plan, node, downstream),
    )


def _find(plan: Plan, node_id: str) -> Node:
    try:
        return plan.node(node_id)
    except KeyError:
        known = ", ".join(n.id for n in plan.nodes)
        raise ConsequencesError(f"no node {node_id!r} in plan {plan.title!r} (it has: {known})") from None


def _direct_dependents(plan: Plan) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {n.id: [] for n in plan.nodes}
    for node in plan.nodes:
        for dep in node.deps:
            found[dep.id].append(node.id)
    return found


def _direct_dependencies(plan: Plan) -> dict[str, list[str]]:
    return {n.id: [dep.id for dep in n.deps] for n in plan.nodes}


def _reachable(start: str, neighbours: dict[str, list[str]]) -> frozenset[str]:
    """Every node reached from `start` by following `neighbours`, without `start` itself."""
    seen: set[str] = set()
    pending = list(neighbours[start])
    while pending:
        current = pending.pop()
        if current not in seen:
            seen.add(current)
            pending.extend(neighbours[current])
    return frozenset(seen)


def _dependent(other: Node, changed: Node) -> Dependent:
    link = next((dep.seam for dep in other.deps if dep.id == changed.id), "indirect")
    return Dependent(id=other.id, title=other.title, kind=other.kind, status=other.status, link=link)


def _shared_files(plan: Plan, node: Node, downstream: frozenset[str]) -> tuple[SharedFile, ...]:
    """Weaver decides what is an overlap; the pairs it passes over are told apart here."""
    reported = {(o.file, o.b if o.a == node.id else o.a): o.reason
                for o in overlaps(plan) if node.id in (o.a, o.b)}
    related = downstream | _reachable(node.id, _direct_dependencies(plan))

    def state(file: str, other: Node) -> tuple[str, str]:
        if (file, other.id) in reported:
            reason = reported[(file, other.id)]
            return ("acknowledged" if reason else "open"), reason
        same_group = bool(node.group) and node.group == other.group
        return ("sequenced" if same_group or other.id in related else "history"), ""

    return tuple(
        SharedFile(file, other.id, other.title, *state(file, other))
        for file in sorted(set(node.files))
        for other in plan.nodes
        if other.id != node.id and file in other.files
    )


def _section(heading: str, lines) -> str:
    return f"{heading}:\n" + ("\n".join(lines) or "(none)")
