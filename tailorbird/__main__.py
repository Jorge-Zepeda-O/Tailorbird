"""The command line: `python -m tailorbird run PLAN NODE --out DIR [--config FILE]`.

Without --config, the config is read from ~/.config/tailorbird/config.toml.

A run says how it runs. `--live` asks the real model, behind the spend cap, on the
real ledger (~/.local/state/tailorbird/ledger.jsonl). `--fake` takes scripted
answers; every call still passes the cap, on a ledger of the run's own, so a fake
run never counts against the real month. `--dry-run` shows the first call and the
worst case and asks nothing.

Exit codes: 0 a summary was written · 1 the run ended without one · 2 refused
before any model was asked · 3 failed after a model was asked · 4 the model asked
a question: read questions.txt.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from decimal import ROUND_UP, Decimal
from pathlib import Path

from weaver import Plan, PlanError, load_plan

from tailorbird.boundary import (BoundaryError, BoundaryRefused, GuardedProvider, Hit, Patterns, describe,
                                 hidden_characters, hidden_in_workspace, load_patterns, scan_request,
                                 scan_workspace)
from tailorbird.brief import Brief, BriefError
from tailorbird.coder import MAX_ATTEMPTS, CoderError, ask, changes, check_start
from tailorbird.config import Config, ConfigError, load_config
from tailorbird.consequences import ConsequencesError, compute_consequences
from tailorbird.gate import GateError, plan_checks
from tailorbird.interfaces import brief_for
from tailorbird.pipeline import RUNNERS, PipelineError, PipelineRun, run_pipeline
from tailorbird.provider import FakeProvider, ProviderError, Request, Response, Usage
from tailorbird.questions import questions_text
from tailorbird.spend import CappedProvider, cost_usd, create_ledger, input_token_bound, worst_case_usd
from tailorbird.synthesizer import SynthError

# Raised by a stage or the cap; anything else is a bug and keeps its traceback.
_STAGE_ERRORS = (ProviderError, PipelineError, BriefError, CoderError, ConsequencesError, GateError, SynthError)


class Refused(Exception):
    """The run is refused before any model was asked."""


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "init-ledger":
            return _init_ledger()
        return _run(args)
    except Refused as refused:
        print(f"tailorbird: refused, no model was asked: {refused}", file=sys.stderr)
        return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tailorbird",
                                     description="Draft one node of a Weaver plan, then summarise it.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run one node through every stage")
    run.add_argument("plan", type=Path, help="the plan file (TOML)")
    run.add_argument("node", help="the id of the node to draft")
    run.add_argument("--out", type=Path, required=True, help="a new folder for the run's output")
    run.add_argument("--config", type=Path,
                     help="prices, the monthly limit and each stage's bounds "
                          "(default: ~/.config/tailorbird/config.toml; see config.example.toml)")
    run.add_argument("--source", type=Path, metavar="DIR",
                     help="a copy of the repository the plan describes: the interfaces of the files the node "
                          "builds on are read from it and shown to the model, read-only")
    run.add_argument("--send-files", action="store_true",
                     help="agree to send the node's own files that already exist in --source to the model whole, "
                          "bodies included; without it such a run is refused, and names them")
    run.add_argument("--after", type=Path, metavar="RUN",
                     help="the output folder of an earlier run of this node that asked: its questions, its attempt "
                          "and any feedback (feedback.txt beside questions.txt) go into the brief, marked as a guess")
    run.add_argument("--patterns", type=Path, metavar="FILE", action="append", default=[],
                     help="a boundary list: words that must never leave the machine, one regex per line; "
                          "joined with the config's boundary_patterns, and at least one list is required")
    run.add_argument("--allowed-handles", type=Path, metavar="FILE", action="append", default=[],
                     help="cross-project handles (project:D-3) that may appear, one per line; joined with the "
                          "config's allowed_handles. Without one, no such handle may appear")
    run.add_argument("--runner", choices=RUNNERS, default="plain",
                     help="plain (default) or langgraph, which refuses to run while tracing is on")
    run.add_argument("--live", action="store_true",
                     help="ask the real model, behind the spend cap, on the real ledger (key: TAILORBIRD_API_KEY); "
                          "not with --fake or --dry-run")
    run.add_argument("--fake", type=Path, metavar="ANSWERS.json",
                     help="scripted answers, a JSON list of strings, on a ledger of the run's own")
    run.add_argument("--dry-run", action="store_true",
                     help="show the first call and the worst-case cost; ask nothing, write nothing")
    commands.add_parser("init-ledger", help="create the empty ledger of live runs, once; never replaces one")
    return parser


def _init_ledger() -> int:
    """A24: the one way a live ledger comes to exist. A live run never creates one, so a ledger that was
    deleted, moved or lost cannot quietly start the month again at $0: no ledger, no call."""
    ledger = default_ledger_path()
    try:
        create_ledger(ledger)
    except ProviderError as problem:
        raise Refused(str(problem)) from None
    print(f"tailorbird: ledger created: {ledger}")
    return 0


def _run(args: argparse.Namespace) -> int:
    if args.live and (args.dry_run or args.fake is not None):
        raise Refused("--live is not allowed with --fake or --dry-run: a live run asks the real model, "
                      "the others never do")
    if not (args.live or args.dry_run or args.fake is not None):
        raise Refused("say how to run: --live for the real model, --fake ANSWERS.json for scripted answers, "
                      "or --dry-run to preview")
    if args.send_files and args.source is None:
        raise Refused("--send-files needs --source: that is where the node's existing files are read from")
    config = _config(args.config)
    patterns = _patterns([*config.boundary_patterns, *args.patterns],
                         [*config.allowed_handles, *args.allowed_handles])
    # A dry run sends nothing, so it may show the existing files without consent.
    plan, brief = _brief(args.plan, args.node, args.source, args.after, args.send_files or args.dry_run)
    if brief.existing and args.runner != "plain":
        raise Refused(f"node {brief.id} changes existing files, which go to the model whole; "
                      f"that is allowed with the plain runner only")
    out = Path(args.out)
    if os.path.lexists(out):  # a dangling link exists too: writing through it would fail after a paid call
        raise Refused(f"{out} already exists; a run only writes into a new folder")
    try:
        check_start(brief, out / "workspace")
    except CoderError as problem:
        raise Refused(str(problem)) from None
    first = _first_request(brief, config)
    # A18: the summary's call also carries the computed facts (dependents' titles, shared files), which the
    # brief does not; they come from the plan alone, so they are checked here too, before anything is paid.
    # A20: so does the gate's text, whose plan checks quote every overlap's groups and free-text reason.
    checked = "\n".join(line for lines in plan_checks(plan) for line in lines)
    hits = (scan_request(patterns, first)
            + patterns.scan(compute_consequences(plan, brief.id).as_text(), "the plan's facts")
            + patterns.scan(checked, "the plan's checks"))
    if hits:
        raise Refused("the plan's text crosses the boundary; nothing was sent:\n" + describe(hits))
    if args.dry_run:
        _dry_run(brief, first, config, args.runner, args.send_files)
        return 0
    if args.live:
        return _live_run(plan, brief, out, config, args.runner, args.source, args.after, args.send_files, patterns)
    return _fake_run(plan, brief, out, config, args.runner, _read_answers(args.fake), args.source, args.after,
                     args.send_files, patterns)


def _patterns(paths: list[Path], allowed: list[Path]) -> Patterns:
    try:
        return load_patterns(paths, allowed)
    except BoundaryError as problem:
        raise Refused(str(problem)) from None


def default_ledger_path() -> Path:
    """The ledger of every live run, outside any repository. Read on every call: HOME is never cached."""
    return Path.home() / ".local" / "state" / "tailorbird" / "ledger.jsonl"


def default_config_path() -> Path:
    """Read on every call: HOME is never cached."""
    return Path.home() / ".config" / "tailorbird" / "config.toml"


def _config(given: Path | None) -> Config:
    """--config when given, with no fallback; otherwise the default file, refused as loudly when absent."""
    path = given if given is not None else default_config_path()
    if given is None and not path.is_file():
        raise Refused(f"no --config given and no config at {path}; copy config.example.toml there and fill it in")
    try:
        return load_config(path)
    except ConfigError as problem:
        raise Refused(str(problem)) from None  # the loader names the file in every refusal


def _brief(path: Path, node_id: str, source: Path | None, after: Path | None,
           send_files: bool) -> tuple[Plan, Brief]:
    try:
        plan = load_plan(path)
        return plan, brief_for(plan, node_id, source, after, send_files)
    except (PlanError, BriefError) as problem:
        raise Refused(str(problem)) from None
    except OSError as problem:
        raise Refused(f"plan {path} cannot be read: {problem}") from None


def _read_answers(path: Path) -> list[str | Response]:
    try:
        answers = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as problem:
        raise Refused(f"scripted answers {path} cannot be read: {problem}") from None
    if not isinstance(answers, list) or not answers or not all(isinstance(a, str) for a in answers):
        raise Refused(f"scripted answers {path} must be a non-empty JSON list of strings")
    return answers


def _fake_run(plan: Plan, brief: Brief, out: Path, config: Config, runner: str,
              answers: list[str | Response], source: Path | None, after: Path | None, send_files: bool,
              patterns: Patterns) -> int:
    with tempfile.TemporaryDirectory(prefix="tailorbird-fake-ledger-") as scratch:
        ledger = Path(scratch) / "ledger.jsonl"
        create_ledger(ledger)
        provider = GuardedProvider(CappedProvider(FakeProvider(answers), ledger, config.cap), patterns)
        return _execute(plan, brief, out, config, runner, provider, "scripted answers", ledger,
                        own_ledger=True, source=source, after=after, send_files=send_files, patterns=patterns)


def _live_run(plan: Plan, brief: Brief, out: Path, config: Config, runner: str, source: Path | None,
              after: Path | None, send_files: bool, patterns: Patterns) -> int:
    from tailorbird import anthropic_provider as live  # the SDK is loaded only for a live run

    for name, stage in (("coder", config.coder), ("summary", config.synth)):
        if stage.thinking_budget:
            raise Refused(f"[{name}] thinking_budget is {stage.thinking_budget}; the live models take no thinking "
                          f"budget, their thinking counts toward max_tokens. Set it to 0.")
    ledger = default_ledger_path()
    if not ledger.is_file():
        raise Refused(f"no ledger at {ledger}: a live run never starts a fresh month by itself. If this is the "
                      f"first live run on this machine, create it with `python -m tailorbird init-ledger`; if a "
                      f"ledger existed, restore it first")
    try:
        provider = GuardedProvider(live.anthropic_provider(ledger, config.cap), patterns)
    except ProviderError as problem:
        raise Refused(str(problem)) from None
    return _execute(plan, brief, out, config, runner, provider, "live", ledger, own_ledger=False, source=source,
                    after=after, send_files=send_files, patterns=patterns)


def _execute(plan: Plan, brief: Brief, out: Path, config: Config, runner: str, provider: GuardedProvider,
             mode: str, ledger: Path, *, own_ledger: bool, source: Path | None, after: Path | None,
             send_files: bool, patterns: Patterns) -> int:
    """Runs the pipeline. A run's own ledger is copied beside its output; the real one is only named."""
    try:
        run = run_pipeline(plan, brief.id, out / "workspace", provider, config.coder, config.synth, runner,
                           source=source, after=after, send_files=send_files)
    except (*_STAGE_ERRORS, OSError) as problem:  # A26: a file error after a call is a failure, not a traceback
        if not provider.passed:
            raise Refused(str(problem)) from None
        if own_ledger:
            _keep(ledger, out)
        if isinstance(problem, BoundaryRefused):
            problem = _drafts_crossed(patterns, out / "workspace", problem)
        return _failed(problem, provider.passed, out)
    shown = f"ledger of this run: {out / 'ledger.jsonl'}" if own_ledger else f"ledger (every live run): {ledger}"
    if run.asked:
        code = _asked(plan, run, out, patterns, provider.passed, f"runner: {runner}", mode, shown)
        if own_ledger:
            _keep(ledger, out)
        return code
    if not run.ok:
        return _no_summary(run)
    summary = run.summary.as_text()
    crossed = scan_workspace(patterns, out / "workspace") + patterns.scan(summary, "the summary")
    hidden = hidden_in_workspace(out / "workspace") + hidden_characters(summary, "the summary")
    _write(out / "gate.txt", run.gate.as_text() + _sent_section(run.brief) + _boundary_section(crossed, patterns)
           + _hidden_section(hidden))
    _write(out / "summary.txt", summary)
    if run.brief.existing:
        _write(out / "changes.diff", "".join(changes(run.brief, run.coded).values()))
    if own_ledger:
        _keep(ledger, out)
    calls = provider.passed
    if crossed or hidden:
        print(f"tailorbird: {brief.id}: the output {_what_failed(crossed, hidden)} after {calls} model call"
              f"{'s' * (calls != 1)}; the gate fails. Read before passing anything on:\n"
              f"{describe(crossed + hidden)}\ngate: {out / 'gate.txt'}", file=sys.stderr)
        return 3
    print(f"tailorbird: {brief.id} {brief.title}: summary written "
          f"(runner: {runner}, {calls} model call{'s' * (calls != 1)}, {mode})\n"
          f"READ FIRST: {out / 'gate.txt'}  (nothing in the workspace has been run)\n"
          f"summary: {out / 'summary.txt'}\n"
          + (f"changes: {out / 'changes.diff'}  (the edits and the new files, against --source)\n"
             if run.brief.existing else "") +
          f"{shown}")
    return 0


def _asked(plan: Plan, run: PipelineRun, out: Path, patterns: Patterns, calls: int, runner: str, mode: str,
           shown: str) -> int:
    """The model asked: its questions are written out, and checked as a draft and a summary would be."""
    text = questions_text(plan, run.facts, run.coded)
    crossed, hidden = patterns.scan(text, "the questions"), hidden_characters(text, "the questions")
    if run.coded.attempt:
        crossed += scan_workspace(patterns, run.coded.attempt)
        hidden += hidden_in_workspace(run.coded.attempt)
    checked = "the attempt and the questions"
    path = out / "questions.txt"
    out.mkdir(parents=True, exist_ok=True)  # an ask without files has written nothing yet
    _write(path, text + _sent_section(run.brief) + _boundary_section(crossed, patterns, checked)
           + _hidden_section(hidden, checked))
    count, plural = len(run.coded.questions), "s" * (len(run.coded.questions) != 1)
    if crossed or hidden:
        print(f"tailorbird: {run.brief.id} asked {count} question{plural}, but the output "
              f"{_what_failed(crossed, hidden)} after {calls} model call{'s' * (calls != 1)}. "
              f"Read before passing anything on:\n{describe(crossed + hidden)}\nquestions: {path}", file=sys.stderr)
        return 3
    attempt = f"{run.coded.attempt}  (a guess, not a draft; nothing in it has been run)" if run.coded.attempt else "none"
    print(f"tailorbird: {run.brief.id} {run.brief.title}: asked {count} question{plural}, so there is no draft "
          f"({runner}, {calls} model call{'s' * (calls != 1)}, {mode})\n"
          f"READ FIRST: {path}\nattempt: {attempt}\n{shown}")
    return 4


def _what_failed(crossed: tuple[Hit, ...], hidden: tuple[Hit, ...]) -> str:
    return " and ".join(name for name, found in (("crosses the boundary", crossed),
                                                 ("holds text that does not show as itself", hidden)) if found)


def _drafts_crossed(patterns: Patterns, workspace: Path, refused: BoundaryRefused) -> Exception:
    """A later request was refused: name the drafted lines that would have gone out in it."""
    hits = scan_workspace(patterns, workspace) if workspace.is_dir() else ()
    if not hits:
        return refused
    return BoundaryRefused("the drafted files cross the boundary, so they were not sent back for a summary:\n"
                           + describe(hits))


def _sent_section(brief: Brief) -> str:
    """A35: the record of what `--send-files` agreed to."""
    if not brief.existing:
        return ""
    return "\nSENT WHOLE to the model, bodies included:\n" + "\n".join(f.as_line() for f in brief.existing) + "\n"


def _boundary_section(hits: tuple[Hit, ...], patterns: Patterns,
                      checked: str = "the drafted files and the summary") -> str:
    if hits:
        return "\nBOUNDARY: FAILED. These lines match the boundary list; nothing here may be passed on:\n" \
               + describe(hits) + "\n"
    count = len(patterns.entries)
    return f"\nBOUNDARY: clean ({checked}, against {count} pattern{'s' * (count != 1)})\n"


def _hidden_section(hits: tuple[Hit, ...], checked: str = "the drafted files and the summary") -> str:
    if not hits:
        return f"HIDDEN TEXT: none (every character in {checked} shows as itself)\n"
    return ("HIDDEN TEXT: FAILED. These lines hold characters that do not show as themselves (bidi controls, "
            "terminal escapes, a bare carriage return, zero-width characters), so what you read is not what "
            "runs. Open them in a hex view before trusting anything:\n" + describe(hits) + "\n")


def _keep(ledger: Path, out: Path) -> None:
    """A run's own ledger goes beside its output, when there is an output folder to hold it."""
    if out.is_dir():
        _write(out / "ledger.jsonl", ledger.read_text(encoding="utf-8"))


def _write(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def _failed(problem: Exception, calls: int, out: Path) -> int:
    folders = [str(folder) for folder in (out / "workspace", out / "attempt") if folder.exists()]
    left = f"left behind: {', '.join(folders)} (not run, not summarised)" if folders else "nothing was written"
    print(f"tailorbird: failed after {calls} model call{'s' * (calls != 1)}: {problem}\n{left}", file=sys.stderr)
    return 3


def _no_summary(run: PipelineRun) -> int:
    coded = run.coded
    if coded.refused:
        reason = "the model refused the request; it was not asked again"
    else:
        reason = (f"the answer failed its checks after {coded.attempts} attempt(s):\n"
                  + "\n".join(f"- {problem}" for problem in coded.problems))
    print(f"tailorbird: {run.brief.id}: nothing was written; {reason}", file=sys.stderr)
    return 1


class _Shown(Exception):
    pass


class _Recorder:
    """Takes the first call as the coder would make it, then stops: no model is asked."""

    request: Request

    def complete(self, request: Request) -> Response:
        self.request = request
        raise _Shown


def _first_request(brief: Brief, config: Config) -> Request:
    """The first call exactly as the coder would make it; no model is asked."""
    recorder = _Recorder()
    try:
        ask(brief, recorder, config.coder)
    except _Shown:
        pass
    return recorder.request


def _dry_run(brief: Brief, first: Request, config: Config, runner: str, send_files: bool) -> None:
    coder_price = config.cap.prices[config.coder.model]
    synth_price = config.cap.prices[config.synth.model]
    whole = (MAX_ATTEMPTS * _bound(coder_price, config.coder.max_tokens, config.coder.thinking_budget)
             + _bound(synth_price, config.synth.max_tokens, config.synth.thinking_budget))
    too_big = input_token_bound(first) > coder_price.max_input_tokens
    whole_files = "" if not brief.existing else (
        "WOULD GO OUT WHOLE, bodies included:\n" + "\n".join(f.as_line() for f in brief.existing)
        + ("\n\n" if send_files else "\nA run sends them only with --send-files.\n\n"))
    print(f"tailorbird: DRY RUN for {brief.id} {brief.title} (runner: {runner}): "
          f"no model is asked and nothing is written.\n\n{whole_files}"
          f"CALL 1 of at most {MAX_ATTEMPTS + 1}: the coder, model {first.model}\n"
          f"--- system ---\n{first.system}\n--- prompt ---\n{first.prompt}\n--- end ---\n"
          f"Later calls (a re-ask, the summary) are built from the answers, so they cannot be shown before a run.\n\n"
          f"WORST-CASE COST, at the price of {first.model} as of {coder_price.as_of} ({coder_price.source}):\n"
          f"  first call: {_usd(worst_case_usd(first, coder_price))}"
          f"{'  (the cap would REFUSE it: the prompt is larger than the price covers)' if too_big else ''}\n"
          f"  whole run: at most {_usd(whole)} ({MAX_ATTEMPTS + 1} calls: {MAX_ATTEMPTS} to the coder and 1 "
          f"for the summary, each with its input at its price's limit)\n"
          f"  monthly limit: ${config.cap.monthly_limit_usd}")


def _bound(price, max_tokens: int, thinking_budget: int) -> Decimal:
    """The most one call can cost when the cap lets it through: input at the price's limit."""
    return cost_usd(Usage(price.max_input_tokens, max_tokens, thinking_budget), price)


def _usd(value: Decimal) -> str:
    return f"${value.quantize(Decimal('0.000001'), rounding=ROUND_UP)}"


if __name__ == "__main__":
    sys.exit(main())
