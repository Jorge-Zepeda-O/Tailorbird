"""The coder stage: one node's brief goes to a model, checked files come back.

One node is one call. The answer is checked for structure only: which files it
holds, and where they would land. Nothing in it is run. If a check fails, the
model is asked once more, with every failing item named. Files are written only
when every check passes, and only into a folder that did not exist before.

The stage comes in pieces a runner can wire: `check_start`, `ask`, `check`,
`may_reask` and `settle`. `run_coder` is those pieces in a plain loop.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from tailorbird.brief import Brief
from tailorbird.provider import Provider, Request, Response, Usage

MAX_ATTEMPTS = 2
_FILE_LINE = re.compile(r"^=== FILE:(.*)===$")
_END_LINE = "=== END FILE ==="

SYSTEM = f"""You write the files for one unit of a software plan.

Answer with file blocks only, one per file, in exactly this form:

=== FILE: path/to/file.py ===
(the complete content of the file)
{_END_LINE}

Write every file listed under FILES TO WRITE, with its path exactly as listed, and no other file.
Each file must be complete: nothing is merged or filled in afterwards."""


class CoderError(ValueError):
    """The stage cannot start: no model was asked."""


@dataclass(frozen=True)
class CoderSettings:
    """The model and the bounds of each call. Configuration; nothing here has a default."""

    model: str
    max_tokens: int
    thinking_budget: int
    timeout_s: float


@dataclass(frozen=True)
class CoderResult:
    """`workspace` and `written` are set only when every check passed."""

    ok: bool
    refused: bool
    attempts: int
    problems: tuple[str, ...]
    written: tuple[str, ...]
    workspace: Path | None
    usage: Usage
    answers: tuple[str, ...]


@dataclass(frozen=True)
class _Block:
    path: str
    content: str
    closed: bool


@dataclass(frozen=True)
class Attempt:
    """One answer and the verdict of its structural check."""

    response: Response
    problems: tuple[str, ...]
    refused: bool
    blocks: tuple[_Block, ...]

    @property
    def ok(self) -> bool:
        return not self.problems


def run_coder(brief: Brief, provider: Provider, workspace: Path, settings: CoderSettings) -> CoderResult:
    """Ask for the node's files, check them, and write them into a new `workspace`."""
    check_start(brief, workspace)
    attempts: tuple[Attempt, ...] = ()
    while not attempts or may_reask(attempts):
        attempts += (check(brief, ask(brief, provider, settings, attempts)),)
    return settle(brief, workspace, attempts)


def check_start(brief: Brief, workspace: Path) -> None:
    """Refuse a run that could not end well, before any model is asked."""
    workspace = Path(workspace)
    if not brief.files:
        raise CoderError(f"node {brief.id} declares no files, so no answer could be checked")
    if workspace.exists():
        raise CoderError(f"workspace {workspace} already exists; the stage only writes into a new folder")
    for folder in workspace.resolve().parents:
        if (folder / ".git").exists():
            raise CoderError(f"workspace {workspace} would sit inside the repository at {folder}")


def may_reask(attempts: tuple[Attempt, ...]) -> bool:
    """The bound on the re-ask: only after a failed answer, never after a refusal."""
    last = attempts[-1]
    return not last.ok and not last.refused and len(attempts) < MAX_ATTEMPTS


def ask(brief: Brief, provider: Provider, settings: CoderSettings,
        previous: tuple[Attempt, ...] = ()) -> Response:
    """Exactly one call: the brief, or the re-ask that names what failed in the last answer."""
    if previous and not may_reask(previous):
        raise CoderError(f"node {brief.id} may not be asked again after {len(previous)} answer(s)")
    prompt = _reask(brief, previous[-1]) if previous else brief.as_text()
    return provider.complete(Request(
        model=settings.model, system=SYSTEM, prompt=prompt, max_tokens=settings.max_tokens,
        thinking_budget=settings.thinking_budget, timeout_s=settings.timeout_s))


def check(brief: Brief, response: Response) -> Attempt:
    """The structural verdict on one answer. Nothing is written and nothing is run."""
    if response.stop_reason == "refusal":
        return Attempt(response, ("the model refused the request",), refused=True, blocks=())
    blocks = _parse(response.text)
    return Attempt(response, _problems(blocks, brief.files, response), refused=False, blocks=tuple(blocks))


def settle(brief: Brief, workspace: Path, attempts: tuple[Attempt, ...]) -> CoderResult:
    """Close the stage: the files are written only when the last answer passed its check."""
    if not attempts:
        raise CoderError(f"node {brief.id} has no answer to settle")
    workspace = Path(workspace)
    last = attempts[-1]
    if last.ok:
        _write(workspace, brief.files, last.blocks)
    usage = Usage(sum(a.response.usage.input_tokens for a in attempts),
                  sum(a.response.usage.output_tokens for a in attempts),
                  sum(a.response.usage.thinking_tokens for a in attempts))
    return CoderResult(ok=last.ok, refused=last.refused, attempts=len(attempts), problems=last.problems,
                       written=brief.files if last.ok else (), workspace=workspace if last.ok else None,
                       usage=usage, answers=tuple(a.response.text for a in attempts))


def _parse(text: str) -> list[_Block]:
    """The file blocks of an answer. Text outside a block is dropped."""
    blocks: list[_Block] = []
    path: str | None = None
    lines: list[str] = []
    for line in text.split("\n"):
        marker = line.rstrip("\r")
        start = _FILE_LINE.match(marker)
        if start or marker == _END_LINE:
            if path is not None:
                blocks.append(_Block(path, "".join(lines), closed=not start))
            path, lines = (start.group(1).strip(), []) if start else (None, [])
        elif path is not None:
            lines.append(line + "\n")
    if path is not None:
        blocks.append(_Block(path, "".join(lines), closed=False))
    return blocks


def _problems(blocks: list[_Block], declared: tuple[str, ...], response: Response) -> tuple[str, ...]:
    """Every structural failure of an answer, each naming the exact item."""
    found: list[str] = []
    if response.stop_reason == "max_tokens":
        found.append("the answer was cut off at the output limit")
    if not blocks:
        found.append("the answer holds no file block")
    counts = Counter(block.path for block in blocks)
    for path, count in counts.items():
        problem = _path_problem(path, declared)
        if problem:
            found.append(problem)
        elif count > 1:
            found.append(f"path {path!r} appears {count} times")
    found += [f"file {block.path!r} has no END FILE line" for block in blocks
              if not block.closed and block.path]
    found += [f"declared file {path!r} is missing" for path in declared if path not in counts]
    return tuple(found)


def _path_problem(path: str, declared: tuple[str, ...]) -> str | None:
    if not path:
        return "a file block has no path"
    if "\\" in path:
        return f"path {path!r} uses a backslash"
    if path.startswith("/"):
        return f"path {path!r} is absolute"
    if path.startswith("~"):
        return f"path {path!r} starts with '~'"
    if ".." in path.split("/"):
        return f"path {path!r} leaves the workspace"
    if path not in declared:
        return f"path {path!r} is not among the declared files: {', '.join(declared)}"
    return None


def _reask(brief: Brief, last: Attempt) -> str:
    listed = "\n".join(f"- {problem}" for problem in last.problems)
    return (f"{brief.as_text()}\nYOUR PREVIOUS ANSWER:\n{last.response.text}\n\n"
            f"IT FAILED THESE CHECKS:\n{listed}\n\n"
            f"Answer again with every file in full, fixing exactly these items.")


def _write(workspace: Path, declared: tuple[str, ...], blocks: tuple[_Block, ...]) -> None:
    """Create the workspace and its files. Each file is created, never replaced."""
    content = {block.path: block.content for block in blocks}
    workspace.mkdir(parents=True)
    root = workspace.resolve()
    for path in declared:
        target = (root / path).resolve()
        if root not in target.parents:
            raise CoderError(f"path {path!r} would land outside the workspace")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(content[path].encode("utf-8"))
