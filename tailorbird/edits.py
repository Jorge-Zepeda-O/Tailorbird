"""Edit blocks: old text and blocks in, new text or named problems out.

A block holds a FIND part and then a REPLACE part, both made of whole lines. Its find must match
exactly once, blocks apply in order, and one bad block means there is no new text at all.

An answer never has to say how a file ends its lines, or that its last line has no newline: both are
read from the file and kept. Pure text work: nothing is read from disk, written or run.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import unified_diff

FIND_LINE = "=== FIND ==="
REPLACE_LINE = "=== REPLACE ==="


@dataclass(frozen=True)
class EditBlock:
    """What stood between the markers of one edit, as it was written."""

    content: str
    closed: bool


@dataclass(frozen=True)
class Edited:
    """`text` is None unless every block applied."""

    text: str | None
    problems: tuple[str, ...]


@dataclass(frozen=True)
class _Line:
    text: str
    end: str  # "\n", "\r\n", or "" for a last line without a newline


def apply_edits(path: str, old: str, blocks: tuple[EditBlock, ...]) -> Edited:
    """The file after every block, or what is wrong with each block that did not apply."""
    before = lines = _lines(old)
    problems: list[str] = []
    for number, block in enumerate(blocks, start=1):
        try:
            lines = _apply(lines, block)
        except _BadBlock as problem:
            problems.append(f"edit {number} of {path!r} {problem}")
    new = _joined(lines, before)
    if not problems and new == old:
        problems.append(f"the edits leave {path!r} unchanged")
    return Edited(None if problems else new, tuple(problems))


class _BadBlock(ValueError):
    """Why a block does not apply, worded to follow its number and path."""


def _apply(lines: list[_Line], block: EditBlock) -> list[_Line]:
    find, replace = _parts(block)
    if not any(text.strip() for text in find):
        raise _BadBlock("finds nothing: its FIND part is empty")
    if find == replace:
        raise _BadBlock("changes nothing: its two parts are the same")
    texts = [line.text for line in lines]
    size = len(find)
    starts = [at for at in range(len(texts) - size + 1) if texts[at:at + size] == find]
    if len(starts) != 1:
        first = next(text.strip() for text in find if text.strip())
        raise _BadBlock(f"matches {len(starts)} times; its FIND part must match whole lines of the file "
                        f"exactly once (it starts with {first[:60]!r})")
    start, stop = starts[0], starts[0] + size
    while find and replace and find[0] == replace[0]:  # lines the block only quotes are left alone
        find, replace, start = find[1:], replace[1:], start + 1
    while find and replace and find[-1] == replace[-1]:
        find, replace, stop = find[:-1], replace[:-1], stop - 1
    near = lines[start:stop] + lines[:start][::-1] + lines
    end = next((line.end for line in near if line.end), "\n")
    return lines[:start] + [_Line(text, end) for text in replace] + lines[stop:]


def _parts(block: EditBlock) -> tuple[list[str], list[str]]:
    if not block.closed:
        raise _BadBlock("has no END EDIT line")
    texts = [line.text for line in _lines(block.content)]
    markers = [text for text in texts if text in (FIND_LINE, REPLACE_LINE)]
    if markers != [FIND_LINE, REPLACE_LINE] or any(text.strip() for text in texts[:texts.index(FIND_LINE)]):
        raise _BadBlock("must hold one FIND part and then one REPLACE part, and nothing before them")
    middle = texts.index(REPLACE_LINE)
    return texts[texts.index(FIND_LINE) + 1:middle], texts[middle + 1:]


def file_diff(path: str, old: str | None, new: str) -> str:
    """One file's change as a git-style unified diff; `old` is None for a new file."""
    head = f"diff --git a/{path} b/{path}\n" + ("new file mode 100644\n" if old is None else "")
    before, after = (["".join((line.text, line.end)) for line in _lines(text or "")] for text in (old, new))
    tab = "\t" * (" " in path)  # ends a name that holds a space, as git and patch expect
    names = ("/dev/null" if old is None else f"a/{path}{tab}", f"b/{path}{tab}")
    return head + "".join(line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n"
                          for line in unified_diff(before, after, *names))


def _lines(text: str) -> list[_Line]:
    """Split at newlines only: any other separator is part of its line."""
    *ended, last = text.split("\n")
    lines = [_Line(line[:-1], "\r\n") if line.endswith("\r") else _Line(line, "\n") for line in ended]
    return lines + [_Line(last, "")] if last else lines


def _joined(lines: list[_Line], before: list[_Line]) -> str:
    """The lines as text, with a final newline exactly where the file had one."""
    usual = next((line.end for line in before if line.end), "\n")
    text = "".join(line.text + (line.end or usual) for line in lines)
    if before and not before[-1].end and lines:
        return text[:-len(lines[-1].end or usual)]
    return text
