"""The pipeline as a graph: brief, coder, check, write, gate, summary.

The graph only connects the stages; each stage is a plain function that works
without it. The one loop is the coder's re-ask, and its bound is the coder's own
(`may_reask`). Every model call goes through the provider handed in, so a capped
provider counts each pass. No model class of the graph framework is used.
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith.run_helpers import tracing_context
from langsmith.utils import tracing_is_enabled
from weaver import Plan

from tailorbird.brief import Brief, build_brief
from tailorbird.coder import (MAX_ATTEMPTS, Attempt, CoderResult, CoderSettings, ask, check, check_start,
                              may_reask, settle)
from tailorbird.consequences import Consequences, compute_consequences
from tailorbird.gate import GateReport, manual_gate
from tailorbird.provider import Provider, Response
from tailorbird.synthesizer import Summary, SynthSettings, synthesize


# brief, write, gate and summary run once; coder and check run once per attempt. One step to spare,
# because the graph framework stops a run that reaches its limit, not one that passes it.
STEP_LIMIT = 4 + 2 * MAX_ATTEMPTS + 1


class PipelineError(RuntimeError):
    """The run cannot start: no model was asked."""


@dataclass(frozen=True)
class PipelineRun:
    """`gate` and `summary` are set only when the coder's files were written."""

    brief: Brief
    facts: Consequences
    coded: CoderResult
    gate: GateReport | None
    summary: Summary | None

    @property
    def ok(self) -> bool:
        return self.summary is not None


class _State(TypedDict, total=False):
    plan: Plan
    node_id: str
    workspace: Path
    brief: Brief
    facts: Consequences
    response: Response
    attempts: tuple[Attempt, ...]
    coded: CoderResult
    gate: GateReport
    summary: Summary


def run_pipeline(plan: Plan, node_id: str, workspace: Path, provider: Provider,
                 coder: CoderSettings, synth: SynthSettings) -> PipelineRun:
    """Run one node through every stage. Stops after the coder if its files were not written.

    The graph runs sealed off from its surroundings. It starts in an empty
    context, so a tracer switched on by the calling code is not inherited; its
    tracing is switched off outright; and its step limit is given here, so the
    environment cannot cut a run short after the model has been paid.
    """
    compiled = build_pipeline(provider, coder, synth)
    start: _State = {"plan": plan, "node_id": node_id, "workspace": Path(workspace), "attempts": ()}

    def sealed() -> _State:
        with tracing_context(enabled=False):
            return compiled.invoke(start, {"recursion_limit": STEP_LIMIT})

    end = contextvars.Context().run(sealed)
    return PipelineRun(end["brief"], end["facts"], end["coded"], end.get("gate"), end.get("summary"))


def build_pipeline(provider: Provider, coder: CoderSettings, synth: SynthSettings):
    """The compiled graph. It keeps no checkpoint and retries nothing. Run it through `run_pipeline`.

    The graph framework can send every node's input and output to a tracing
    service when the environment switches that on, so no graph is built then.
    """
    if tracing_is_enabled():
        raise PipelineError("tracing to an outside service is switched on in the environment; "
                            "a run would send the plan and the model's answers there")

    def brief_node(state: _State) -> _State:
        brief = build_brief(state["plan"], state["node_id"])
        check_start(brief, state["workspace"])
        return {"brief": brief, "facts": compute_consequences(state["plan"], state["node_id"])}

    def coder_node(state: _State) -> _State:
        return {"response": ask(state["brief"], provider, coder, state["attempts"])}

    def check_node(state: _State) -> _State:
        return {"attempts": state["attempts"] + (check(state["brief"], state["response"]),)}

    def after_check(state: _State) -> Literal["coder", "write"]:
        return "coder" if may_reask(state["attempts"]) else "write"

    def write_node(state: _State) -> _State:
        return {"coded": settle(state["brief"], state["workspace"], state["attempts"])}

    def after_write(state: _State) -> Literal["gate", "__end__"]:
        return "gate" if state["coded"].ok else END

    def gate_node(state: _State) -> _State:
        return {"gate": manual_gate(state["plan"], state["node_id"], state["workspace"])}

    def summary_node(state: _State) -> _State:
        return {"summary": synthesize(state["plan"], state["brief"], state["coded"], state["gate"],
                                      state["facts"], provider, synth)}

    graph = StateGraph(_State)
    for name, action in (("brief", brief_node), ("coder", coder_node), ("check", check_node),
                         ("write", write_node), ("gate", gate_node), ("summary", summary_node)):
        graph.add_node(name, action)
    graph.add_edge(START, "brief")
    graph.add_edge("brief", "coder")
    graph.add_edge("coder", "check")
    graph.add_conditional_edges("check", after_check)
    graph.add_conditional_edges("write", after_write)
    graph.add_edge("gate", "summary")
    graph.add_edge("summary", END)
    return graph.compile(checkpointer=False)
