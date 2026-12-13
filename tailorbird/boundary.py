"""The boundary guard: no word on the boundary list goes out, and a draft or summary carrying one fails.

A project keeps a private list of words that must never leave the machine (names, private
project names): one extended regex per line, matched without regard to case, '#' lines and
blank lines skipped. Several files are read as one list. The list is required: none at all, a
missing file, or a file without patterns is refused, never read as "clean".

The guard sits where the risk starts: every request is scanned before it is sent, so a word
never reaches the model, and a draft that carries one is never sent back for its summary. A hit
names its place and the pattern's file and line, never the text it matched, so a report can be
shown or pasted anywhere.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tailorbird.provider import ProviderError, Request, Response
from tailorbird.spend import CappedProvider


class BoundaryError(ValueError):
    """The boundary list cannot be used; nothing was scanned."""


class BoundaryRefused(ProviderError):
    """A request carried a word on the boundary list; it was not sent."""


@dataclass(frozen=True)
class Hit:
    place: str
    pattern_file: Path
    pattern_line: int

    def __str__(self) -> str:
        return f"{self.place} (pattern {self.pattern_file} line {self.pattern_line})"


@dataclass(frozen=True)
class _Pattern:
    file: Path
    line: int
    regex: re.Pattern[str]


@dataclass(frozen=True)
class Patterns:
    entries: tuple[_Pattern, ...]

    def scan(self, text: str, place: str) -> tuple[Hit, ...]:
        """Every line of `text` that a pattern matches, named `<place> line <n>`."""
        return tuple(Hit(f"{place} line {number}", entry.file, entry.line)
                     for number, line in enumerate(text.splitlines(), start=1)
                     for entry in self.entries if entry.regex.search(line))


def load_patterns(paths: Sequence[Path]) -> Patterns:
    if not paths:
        raise BoundaryError("no boundary patterns: name a list with --patterns FILE or boundary_patterns in the "
                            "config; a run without one is refused, never read as clean")
    return Patterns(tuple(entry for path in paths for entry in _read(Path(path))))


def _read(path: Path) -> list[_Pattern]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as problem:
        raise BoundaryError(f"boundary patterns {path} cannot be read: {problem}") from None
    entries = []
    for number, line in enumerate(lines, start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            regex = re.compile(line, re.IGNORECASE)
        except re.error as problem:
            raise BoundaryError(f"boundary patterns {path} line {number} is not a pattern: {problem}") from None
        if regex.search(""):
            raise BoundaryError(f"boundary patterns {path} line {number} matches empty text, so it would match "
                                f"every line")
        entries.append(_Pattern(path, number, regex))
    if not entries:
        raise BoundaryError(f"boundary patterns {path} holds no patterns; an empty list is refused, never read "
                            f"as clean")
    return entries


def scan_request(patterns: Patterns, request: Request) -> tuple[Hit, ...]:
    return patterns.scan(request.system, "the system prompt") + patterns.scan(request.prompt, "the prompt")


def scan_workspace(patterns: Patterns, workspace: Path) -> tuple[Hit, ...]:
    """Every drafted file, read as text and never run; each named by its path in the workspace."""
    hits: list[Hit] = []
    for path in sorted(p for p in workspace.rglob("*") if p.is_file()):
        text = path.read_text(encoding="utf-8", errors="replace")
        hits += patterns.scan(text, path.relative_to(workspace).as_posix())
    return tuple(hits)


def describe(hits: Sequence[Hit]) -> str:
    return "\n".join(f"- {hit}" for hit in hits)


class GuardedProvider:
    """Scans each request before the inner provider sees it; `passed` is the inner provider's count."""

    def __init__(self, inner: CappedProvider, patterns: Patterns) -> None:
        self._inner = inner
        self._patterns = patterns

    @property
    def passed(self) -> int:
        return self._inner.passed

    def complete(self, request: Request) -> Response:
        hits = scan_request(self._patterns, request)
        if hits:
            raise BoundaryRefused("the request crosses the boundary and was not sent:\n" + describe(hits))
        return self._inner.complete(request)
