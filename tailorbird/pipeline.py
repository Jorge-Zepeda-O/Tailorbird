"""One node through every stage: brief, coder, gate, summary.

There are two runners. The plain one is a few lines of Python and is the
default. The other connects the same stages as a LangGraph graph and runs only
when it is asked for by name; until then, nothing of that framework is loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from weaver import Plan

from tailorbird.brief import Brief
from tailorbird.coder import CoderResult, CoderSettings, run_coder
from tailorbird.interfaces import brief_for
from tailorbird.consequences import Consequences, compute_consequences
from tailorbird.gate import GateReport, manual_gate
from tailorbird.provider import Provider
from tailorbird.synthesizer import Summary, SynthSettings, synthesize

RUNNERS = ("plain", "langgraph")


class PipelineError(RuntimeError):
    """The run cannot start: no model was asked."""


@dataclass(frozen=True)
class PipelineRun:
    """`gate` and `summary` are set only when the coder's files were written, so not when it asked."""

    brief: Brief
    facts: Consequences
    coded: CoderResult
    gate: GateReport | None
    summary: Summary | None

    @property
    def ok(self) -> bool:
        return self.summary is not None

    @property
    def asked(self) -> bool:
        return self.coded.asked


def run_pipeline(plan: Plan, node_id: str, workspace: Path, provider: Provider,
                 coder: CoderSettings, synth: SynthSettings, runner: str = "plain",
                 source: Path | None = None, after: Path | None = None,
                 send_files: bool = False) -> PipelineRun:
    """Run one node through every stage. Stops after the coder if its files were not written: it failed, or it asked.

    With `source`, the brief carries the interfaces of the files the node builds on (A12).
    With `after`, it carries an earlier try at the node, marked as a guess (A33).
    `send_files` agrees to send the node's existing files whole (A35). The graph runner is never told of it,
    so there such a node stays refused.
    """
    if runner not in RUNNERS:
        raise PipelineError(f"unknown runner {runner!r}; the runners are: {', '.join(RUNNERS)}")
    if runner == "plain":
        return _run_plain(plan, node_id, Path(workspace), provider, coder, synth, source, after, send_files)
    return _run_graph(plan, node_id, Path(workspace), provider, coder, synth, source, after)


def _run_plain(plan: Plan, node_id: str, workspace: Path, provider: Provider,
               coder: CoderSettings, synth: SynthSettings, source: Path | None,
               after: Path | None, send_files: bool) -> PipelineRun:
    brief = brief_for(plan, node_id, source, after, send_files)
    facts = compute_consequences(plan, node_id)
    coded = run_coder(brief, provider, workspace, coder)
    if not coded.ok:
        return PipelineRun(brief, facts, coded, None, None)
    gate = manual_gate(plan, node_id, workspace, brief.existing)
    return PipelineRun(brief, facts, coded, gate, synthesize(plan, brief, coded, gate, facts, provider, synth))


def _run_graph(plan: Plan, node_id: str, workspace: Path, provider: Provider,
               coder: CoderSettings, synth: SynthSettings, source: Path | None,
               after: Path | None) -> PipelineRun:
    from tailorbird.graph import run_graph  # loaded only here, so a plain run never loads the framework

    return run_graph(plan, node_id, workspace, provider, coder, synth, source, after)
