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
import unicodedata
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
    """`rule` says what matched, never the text it matched."""

    place: str
    rule: str

    def __str__(self) -> str:
        return f"{self.place} ({self.rule})"


@dataclass(frozen=True)
class _Pattern:
    file: Path
    line: int
    regex: re.Pattern[str]


# A15: a decision or thread handle of another project (`project:D-3`) points into private docs.
# The shape is the one the scan hooks use.
# Any case: `other:d-3` points into the same docs. No space after the colon: prose like "Decision: D-12" is common.
HANDLE = re.compile(r"[A-Za-z0-9_.-]+:[DT]-[0-9]+", re.IGNORECASE)
_HANDLE_RULE = "a cross-project handle not on the allowed list"
# The indent and comment markers a wrapped line starts with (`#`, `//`, `*`, `--`, `;`).
_CONTINUATION = re.compile(r"^[\s#/*;-]*")
# The dashes a reader takes for '-': hyphens, the non-breaking hyphen, dashes, minus signs.
_DASHES = str.maketrans({dash: "-" for dash in "‐‑‒–—―−﹘﹣－"})


def _folded(text: str) -> str:
    """`text` as a reader reads it: compatibility forms composed (NFKC), invisible format characters
    (soft hyphen, zero-width spaces and joiners, bidi controls) removed, every dash taken as '-'.
    Folding works line by line, so line numbers are kept."""
    composed = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in composed if unicodedata.category(ch) != "Cf").translate(_DASHES)


def _views(line: str) -> tuple[str, ...]:
    folded = _folded(line)
    return (line,) if folded == line else (line, folded)


@dataclass(frozen=True)
class Patterns:
    entries: tuple[_Pattern, ...]
    allowed_handles: frozenset[str] = frozenset()

    def scan(self, text: str, place: str) -> tuple[Hit, ...]:
        """Every line of `text` that a pattern matches, or that cites a handle not allowed, as `<place> line <n>`;
        and every pair of adjacent lines a pattern matches only when joined, as `<place> lines <n>-<n+1>`.
        Each line is read as it stands and as a reader reads it (`_folded`), so a word in decomposed
        Unicode, with an invisible character inside it, or with another dash is still that word."""
        hits: list[Hit] = []
        lines = text.splitlines()

        def matches(regex: re.Pattern[str], line: str) -> bool:
            return any(regex.search(view) for view in _views(line))

        for number, line in enumerate(lines, start=1):
            where = f"{place} line {number}"
            hits += [Hit(where, f"pattern {entry.file} line {entry.line}")
                     for entry in self.entries if matches(entry.regex, line)]
            # Found in any case and any dash; allowed only as listed, exactly (an allowance stays narrow).
            handles = {handle for view in _views(line) for handle in HANDLE.findall(view)}
            hits += [Hit(where, _HANDLE_RULE) for handle in sorted(handles) if handle not in self.allowed_handles]
            # A21: a name wrapped onto the next line, as a comment or docstring does it. The pair is read
            # joined by one space, the next line without its indent or comment markers; it counts only
            # when neither line matches the same pattern alone, so no hit is reported twice.
            if number < len(lines):
                following = lines[number]
                joined = f"{line.rstrip()} {_CONTINUATION.sub('', following)}"
                hits += [Hit(f"{place} lines {number}-{number + 1}", f"pattern {entry.file} line {entry.line}")
                         for entry in self.entries
                         if matches(entry.regex, joined)
                         and not matches(entry.regex, line) and not matches(entry.regex, following)]
        return tuple(hits)


def load_patterns(paths: Sequence[Path], allowed: Sequence[Path] = ()) -> Patterns:
    """The pattern lists as one, and the allowed-handle lists as one. No allowed list allows no handle."""
    if not paths:
        raise BoundaryError("no boundary patterns: name a list with --patterns FILE or boundary_patterns in the "
                            "config; a run without one is refused, never read as clean")
    return Patterns(tuple(entry for path in paths for entry in _read(Path(path))),
                    frozenset(handle for path in allowed for handle in _read_handles(Path(path))))


def _read_handles(path: Path) -> list[str]:
    """One handle per line, exactly as cited; a line of any other shape is a typo, and refused."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as problem:
        raise BoundaryError(f"boundary: allowed handles {path} cannot be read: {problem}") from None
    handles = []
    for number, line in enumerate(lines, start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not HANDLE.fullmatch(line):
            raise BoundaryError(f"boundary: allowed handles {path} line {number} is not a handle like project:D-3")
        handles.append(line)
    return handles


def _read(path: Path) -> list[_Pattern]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as problem:
        raise BoundaryError(f"boundary patterns {path} cannot be read: {problem}") from None
    entries = []
    for number, line in enumerate(lines, start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line != line.strip():
            raise BoundaryError(f"boundary patterns {path} line {number} starts or ends with whitespace, which the "
                                f"pattern would require without anyone seeing it; write \\s or [ ] where a space "
                                f"is meant")
        try:
            regex = re.compile(unicodedata.normalize("NFKC", line), re.IGNORECASE)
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


def _hidden(ch: str) -> bool:
    # Control characters (a tab aside), format characters (bidi controls, zero-width characters, the soft
    # hyphen) and line or paragraph separators: none of them shows as itself in an editor or a terminal.
    return ch != "\t" and unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp")


def hidden_characters(text: str, place: str) -> tuple[Hit, ...]:
    """Every line of `text` holding a character that does not show as itself, as `<place> line <n>`, named by
    code point. The gate rests on a person reading the draft (D-4); text that displays as something other
    than what it is (Trojan Source bidi controls, terminal escapes, a bare carriage return that lets a
    later part of the line overwrite what came before) fools that reader. Lines are split on '\\n' only,
    so a bare '\\r' stays visible; a '\\r\\n' line ending is not a hit."""
    hits: list[Hit] = []
    for number, line in enumerate(text.split("\n"), start=1):
        line = line.removesuffix("\r")
        found = sorted({ord(ch) for ch in line if _hidden(ch)})
        if found:
            shown = ", ".join(f"U+{point:04X}" for point in found[:5]) + (", …" if len(found) > 5 else "")
            hits.append(Hit(f"{place} line {number}", f"hidden characters: {shown}"))
    return tuple(hits)


def hidden_in_workspace(workspace: Path) -> tuple[Hit, ...]:
    hits: list[Hit] = []
    for path in sorted(p for p in workspace.rglob("*") if p.is_file()):
        # The bytes, not read_text(): universal newlines would turn a bare '\r' into '\n' and hide it.
        text = path.read_bytes().decode("utf-8", errors="replace")
        hits += hidden_characters(text, path.relative_to(workspace).as_posix())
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
