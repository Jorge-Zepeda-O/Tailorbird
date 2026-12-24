"""An earlier try, read back from its run folder for the next run of the same node (A33).

Only a run that asked can be read back. Its questions come with the attempt, and
so does any feedback given: remarks written between the questions in
`questions.txt`, and a `feedback.txt` beside it. What the brief makes of it is
walled off as a guess; the answer itself belongs in the plan.
"""

from __future__ import annotations

from pathlib import Path

from tailorbird.brief import Brief, BriefError, Earlier, Interface

REPORT = "questions.txt"
FEEDBACK = "feedback.txt"


class EarlierError(BriefError):
    """The earlier run cannot be shown as asked."""


def read_earlier(run: Path, brief: Brief) -> Earlier:
    """The questions, the attempt's files and the feedback of `run`, which has to be a run of this node."""
    run = Path(run)
    report = _read(run, REPORT)
    if report is None:
        raise EarlierError(f"{run} holds no {REPORT}, so it is not a run that asked")
    first = report.split("\n", 1)[0]
    if first != f"{brief.id} ASKED: {brief.title}":
        raise EarlierError(f"{run} is not a run of {brief.id} ({brief.title}); its report starts: {first[:100]}")
    start = report.find("\nQUESTION 1: ")
    end = report.find("\nATTEMPT:", start)
    if start < 0 or end < 0:
        raise EarlierError(f"no questions can be read from {run / REPORT}")
    drafted = ((path, _read(run, f"attempt/{path}")) for path in brief.files)
    return Earlier(questions=report[start:end].strip(),
                   files=tuple(Interface(path, text) for path, text in drafted if text is not None),
                   feedback=(_read(run, FEEDBACK) or "").strip())


def _read(run: Path, name: str) -> str | None:
    """The text of one file of the run, or None without one. A link that leads out of the run is refused:
    what is read here goes to the model."""
    path = run / name
    if not path.is_file():
        return None
    if not path.resolve().is_relative_to(run.resolve()):
        raise EarlierError(f"{path} leads out of the run's folder")
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as problem:
        raise EarlierError(f"{path} cannot be read: {problem}") from None
