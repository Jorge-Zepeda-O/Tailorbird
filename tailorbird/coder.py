"""The coder stage: one node's brief goes to a model, checked files come back.

One node is one call. The answer is checked for structure only: which files it
holds, and where they would land. Nothing in it is run. If a check fails, the
model is asked once more, with every failing item named. Files are written only
when every check passes, and only into a folder that did not exist before.

An answer may also ask: up to three questions, beside a best attempt that may be
incomplete. That is neither a draft nor a failure. It is not asked again, and
its files go into `attempt/`, beside the workspace that is never made.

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
MAX_QUESTIONS = 3
_FILE_LINE = re.compile(r"^=== FILE:(.*)===$")
_END_LINE = "=== END FILE ==="
_QUESTION_LINE = "=== QUESTION ==="
_END_QUESTION_LINE = "=== END QUESTION ==="
_PARTS = ("SPEC", "READINGS", "TAKEN", "FILES")
_PART_LINE = re.compile(rf"^({'|'.join(_PARTS)}):(.*)$")

SYSTEM = f"""You write the files for one unit of a software plan.

Answer with file blocks, one per file, in exactly this form:

=== FILE: path/to/file ===
(the complete content of the file)
{_END_LINE}

Write every file listed under FILES TO WRITE, with its path exactly as listed, and no other file.
Each file must be complete: nothing is merged or filled in afterwards.

If the spec can be read in two or more ways that would give different behaviour, or leaves out something that changes behaviour, ask. Do not ask to confirm what the spec already says, and do not ask about style or naming. Most specs need no question.
To ask, add at most {MAX_QUESTIONS} questions after the files, each in exactly this form:

{_QUESTION_LINE}
SPEC: (the line of the spec it is about, or what is missing)
READINGS:
- (one possible reading)
- (another possible reading)
TAKEN: (the reading your files follow for now)
FILES: (which of the files to write depend on it, separated by commas)
{_END_QUESTION_LINE}

Write your best attempt at the files as well, following the readings you took. Only when you ask may a file be left out."""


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
class Question:
    """Something the spec leaves open, and what the attempt assumed about it."""

    spec: str
    readings: tuple[str, ...]
    taken: str
    files: tuple[str, ...]


@dataclass(frozen=True)
class CoderResult:
    """`workspace` and `written` are set only for a draft: every check passed and nothing was asked."""

    ok: bool
    refused: bool
    attempts: int
    problems: tuple[str, ...]
    written: tuple[str, ...]
    workspace: Path | None
    usage: Usage
    answers: tuple[str, ...]
    questions: tuple[Question, ...] = ()  # set only for an ask, as are the next two
    attempt: Path | None = None  # the folder of the guess; None when the ask held no file
    attempted: tuple[str, ...] = ()

    @property
    def asked(self) -> bool:
        return bool(self.questions)


@dataclass(frozen=True)
class _Block:
    path: str
    content: str
    closed: bool


@dataclass(frozen=True)
class _RawQuestion:
    """A question block as it was written: each part's lines, before any check."""

    parts: tuple[tuple[str, tuple[str, ...]], ...]
    closed: bool

    def lines(self, name: str) -> tuple[str, ...]:
        return next((lines for part, lines in self.parts if part == name), ())


@dataclass(frozen=True)
class Attempt:
    """One answer and the verdict of its structural check."""

    response: Response
    problems: tuple[str, ...]
    refused: bool
    blocks: tuple[_Block, ...]
    questions: tuple[Question, ...] = ()  # set only when every check passed

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def asked(self) -> bool:
        return bool(self.questions)


def run_coder(brief: Brief, provider: Provider, workspace: Path, settings: CoderSettings) -> CoderResult:
    """Ask for the node's files, check them, and write them into a new `workspace`."""
    check_start(brief, workspace)
    attempts: tuple[Attempt, ...] = ()
    while not attempts or may_reask(attempts):
        attempts += (check(brief, ask(brief, provider, settings, attempts)),)
    return settle(brief, workspace, attempts)


def attempt_folder(workspace: Path) -> Path:
    """Where an ask's files go: beside the workspace, under a name nobody merges by habit."""
    return Path(workspace).with_name("attempt")


def check_start(brief: Brief, workspace: Path) -> None:
    """Refuse a run that could not end well, before any model is asked."""
    workspace = Path(workspace)
    if not brief.files:
        raise CoderError(f"node {brief.id} declares no files, so no answer could be checked")
    for folder in (workspace, attempt_folder(workspace)):
        if folder.exists():
            raise CoderError(f"workspace {folder} already exists; the stage only writes into a new folder")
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
    blocks, raw = _parse(response.text)
    problems = _problems(blocks, raw, brief.files, response)
    return Attempt(response, problems, refused=False, blocks=tuple(blocks),
                   questions=() if problems else tuple(_question(q) for q in raw))


def settle(brief: Brief, workspace: Path, attempts: tuple[Attempt, ...]) -> CoderResult:
    """Close the stage. A draft that passed its check goes into the workspace, an ask's files into `attempt/`,
    and a failed answer nowhere."""
    if not attempts:
        raise CoderError(f"node {brief.id} has no answer to settle")
    workspace = Path(workspace)
    last = attempts[-1]
    drafted = last.ok and not last.asked
    if drafted:
        _write(workspace, brief.files, last.blocks)
    given = {block.path for block in last.blocks}
    attempted = tuple(path for path in brief.files if path in given) if last.asked else ()
    attempt = attempt_folder(workspace) if attempted else None
    if attempt:
        _write(attempt, attempted, last.blocks)
    usage = Usage(sum(a.response.usage.input_tokens for a in attempts),
                  sum(a.response.usage.output_tokens for a in attempts),
                  sum(a.response.usage.thinking_tokens for a in attempts))
    return CoderResult(ok=drafted, refused=last.refused, attempts=len(attempts), problems=last.problems,
                       written=brief.files if drafted else (), workspace=workspace if drafted else None,
                       usage=usage, answers=tuple(a.response.text for a in attempts), questions=last.questions,
                       attempt=attempt, attempted=attempted)


def _parse(text: str) -> tuple[list[_Block], list[_RawQuestion]]:
    """The file and question blocks of an answer. Text outside a block is dropped.

    A line that starts a block always starts one, even inside another block. The block it cuts off counts
    as never closed, so a question in the middle of a file is a failed check and never file content.
    """
    blocks: list[_Block] = []
    questions: list[_RawQuestion] = []
    path: str | None = None  # the open file's path
    asking = False  # a question is open
    lines: list[str] = []

    def close(ended_by: str) -> None:
        if asking:
            questions.append(_RawQuestion(_parts(lines), closed=ended_by == _END_QUESTION_LINE))
        elif path is not None:
            blocks.append(_Block(path, "".join(lines), closed=ended_by == _END_LINE))

    for line in text.split("\n"):
        marker = line.rstrip("\r")
        start = _FILE_LINE.match(marker)
        if start or marker in (_END_LINE, _QUESTION_LINE, _END_QUESTION_LINE):
            close(marker)
            path = start.group(1).strip() if start else None
            asking = marker == _QUESTION_LINE
            lines = []
        elif asking or path is not None:
            lines.append(line + "\n")
    close("")
    return blocks, questions


def _parts(lines: list[str]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """A question's parts in the order given, each with its non-blank lines, stripped."""
    parts: list[tuple[str, list[str]]] = []
    for line in lines:
        start = _PART_LINE.match(line.strip())
        if start:
            parts.append((start.group(1), []))
        text = start.group(2).strip() if start else line.strip()
        if parts and text:
            parts[-1][1].append(text)
    return tuple((name, tuple(texts)) for name, texts in parts)


def _question(raw: _RawQuestion) -> Question:
    return Question(spec=" ".join(raw.lines("SPEC")), readings=_readings(raw),
                    taken=" ".join(raw.lines("TAKEN")), files=_named_files(raw))


def _readings(raw: _RawQuestion) -> tuple[str, ...]:
    """One reading per `- ` line; a line without the dash continues the reading above it."""
    found: list[str] = []
    for line in raw.lines("READINGS"):
        if line == "-":
            continue
        if line.startswith("- ") or not found:
            found.append(line.removeprefix("- ").strip())
        else:
            found[-1] += f" {line}"
    return tuple(found)


def _named_files(raw: _RawQuestion) -> tuple[str, ...]:
    names = (name.strip().removeprefix("- ").strip(" `") for line in raw.lines("FILES") for name in line.split(","))
    return tuple(name for name in names if name)


def _problems(blocks: list[_Block], questions: list[_RawQuestion], declared: tuple[str, ...],
              response: Response) -> tuple[str, ...]:
    """Every structural failure of an answer, each naming the exact item."""
    found: list[str] = []
    if response.stop_reason == "max_tokens":
        found.append("the answer was cut off at the output limit")
    if not blocks and not questions:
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
    if not questions:  # an attempt beside a question may be incomplete
        found += [f"declared file {path!r} is missing" for path in declared if path not in counts]
    if len(questions) > MAX_QUESTIONS:
        found.append(f"the answer holds {len(questions)} questions; at most {MAX_QUESTIONS} are allowed")
    for number, question in enumerate(questions, start=1):
        found += [f"question {number} {problem}" for problem in _question_problems(question, declared)]
    return tuple(found)


def _question_problems(raw: _RawQuestion, declared: tuple[str, ...]) -> list[str]:
    if not raw.closed:
        return ["has no END QUESTION line"]
    counts = Counter(name for name, _ in raw.parts)
    found = [f"gives {name} twice" for name in _PARTS if counts[name] > 1]
    found += [f"has no {name}" for name in _PARTS if counts[name] < 2 and not raw.lines(name)]
    if len(_readings(raw)) == 1:
        found.append("gives only one reading; a question needs at least two")
    found += [f"names {path!r}, which is not among the declared files: {', '.join(declared)}"
              for path in _named_files(raw) if path not in declared]
    return found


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
    _, questions = _parse(last.response.text)
    everything = "every file and every question" if questions else "every file"
    return (f"{brief.as_text()}\nYOUR PREVIOUS ANSWER:\n{last.response.text}\n\n"
            f"IT FAILED THESE CHECKS:\n{listed}\n\n"
            f"Answer again with {everything} in full, fixing exactly these items.")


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
