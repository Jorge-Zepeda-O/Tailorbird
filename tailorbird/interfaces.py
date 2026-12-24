"""The interfaces a node builds on: extracted from source, never written by hand (A12).

A model drafting a new file has to use code that already exists, so it needs that code's
shape: classes, fields, signatures and the first line of each docstring, and nothing of the
bodies. The source is parsed with `ast`, never imported, so nothing in it runs. Because the
text is computed from the code, it cannot drift from it.

A C or C++ header is already an interface, so it is shown whole and nothing parses it (A27).
A project header it includes that no upstream node lists is named as not shown (A28).

The files shown are those of the nodes the node builds on, read from a source folder (a
throwaway copy of the real repository). They are read-only context: the coder still writes
only the node's own files.

One of the node's own files that is already in the source is another matter: changing it takes
its bodies too, so it is shown whole. That is more than an interface leaving the machine, so
`brief_for` refuses it until the caller says otherwise (A35).
"""

from __future__ import annotations

import ast
import posixpath
import re
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from weaver import Plan

from tailorbird.brief import Brief, BriefError, Existing, Interface, build_brief
from tailorbird.earlier import read_earlier

# About 10k tokens: well inside the price's input bound, and a refusal rather than a trim above it.
LIMIT_CHARS = 40_000
# A14: long enough for a real lookup table (Weaver's DIMENSIONS); past it, the elision says so,
# because a bare `...` is also a legal Python value.
_SHORT_VALUE = 1024
_NOT_PYTHON = "(not Python: not shown)"
_HEADERS = (".h", ".hpp", ".hh", ".hxx")
_C_SOURCES = (".c", ".cc", ".cpp", ".cxx")
_C_SOURCE = "(C or C++ source: not shown, its interface is its header)"
_QUOTED_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"\n]+)"', re.MULTILINE)


class InterfaceError(BriefError):
    """The interfaces cannot be shown as asked."""


def extract(source: str, path: str) -> str:
    """The interface of one Python file, as text. Same source, same text."""
    try:
        module = ast.parse(source, filename=path)
    except SyntaxError as problem:
        raise InterfaceError(f"{path} does not parse: {problem.msg} (line {problem.lineno})") from None
    lines = _docstring(module, "")
    blocks = [lines] if lines else []
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _public(node.name):
            blocks.append(_function(node, ""))
        elif isinstance(node, ast.ClassDef) and _public(node.name):
            blocks.append(_class(node))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            line = _constant(node)
            if line:
                blocks.append([line])
    return "\n\n".join("\n".join(block) for block in blocks)


def brief_for(plan: Plan, node_id: str, source: Path | None = None, after: Path | None = None,
              send_files: bool = False) -> Brief:
    """The one way every runner and the command line builds a node's brief.

    A node whose files already exist in `source` is refused without `send_files`: its brief holds them whole.
    """
    brief = build_brief(plan, node_id)
    if source is not None:
        brief = attach_interfaces(brief, source)
    if brief.existing and not send_files:
        raise InterfaceError(
            f"node {node_id} changes files that are already in the source, so they would go to the model whole, "
            f"bodies included:\n" + "\n".join(f.as_line() for f in brief.existing)
            + "\nTo agree, add --send-files (plain runner only); --dry-run shows exactly what would go out. "
              "To have a file drafted from nothing instead, leave it out of the source copy")
    return replace(brief, earlier=read_earlier(after, brief)) if after is not None else brief


def attach_interfaces(brief: Brief, source: Path, *, limit_chars: int = LIMIT_CHARS) -> Brief:
    """The brief with the interfaces of every upstream file and the node's own existing files, read from `source`."""
    source = Path(source)
    if not source.is_dir():
        raise InterfaceError(f"source {source} is not a folder")
    root = source.resolve()
    existing = _existing(brief, root, source)
    own = {file.path for file in existing}  # shown whole already, and not read-only
    shown: dict[str, Interface] = {}
    for upstream in brief.upstream:
        for rel in upstream.files:
            if rel not in shown and rel not in own:
                shown[rel] = Interface(rel, _read(root, source, rel, upstream.id))
    total = sum(len(i.text) for i in (*existing, *shown.values()))
    if total > limit_chars:
        raise InterfaceError(f"what would be shown from the source comes to {total} characters, over the bound of "
                             f"{limit_chars}; it is refused, not trimmed")
    whole = [*(Interface(f.path, f.text) for f in existing if f.path.endswith((*_HEADERS, *_C_SOURCES))),
             *(i for i in shown.values() if i.path.endswith(_HEADERS))]
    return replace(brief, interfaces=tuple(shown.values()), not_shown=_not_shown(whole), existing=existing)


def _existing(brief: Brief, root: Path, source: Path) -> tuple[Existing, ...]:
    """The node's own files that are in the source already, byte for byte. One that is not there is a new file."""
    found = []
    for rel in brief.files:
        candidate = _inside(root, source, rel, f"file {rel} (node {brief.id})")
        if candidate.is_file():
            try:
                found.append(Existing(rel, candidate.read_bytes().decode("utf-8")))
            except (OSError, UnicodeDecodeError) as problem:
                raise InterfaceError(f"file {rel} (node {brief.id}) cannot be read: {problem}") from None
        elif candidate.exists():
            raise InterfaceError(f"file {rel} (node {brief.id}) is in the source {source}, but it is not a file")
    return tuple(found)


def _inside(root: Path, source: Path, rel: str, name: str) -> Path:
    """The path of `rel` in the source. One that leads out of it, by itself or over a link, is refused."""
    candidate = root / rel
    if Path(rel).is_absolute() or not candidate.resolve().is_relative_to(root):
        raise InterfaceError(f"{name} leads outside the source {source}")
    return candidate


def _not_shown(headers: Iterable[Interface]) -> tuple[str, ...]:
    """The quoted includes no file shown whole answers, in order of first appearance, each once.

    The include path is the build's business, so a header counts as shown when its path ends in
    the included name, or sits where the name points from the including file.
    """
    shown = {header.path for header in headers}
    missing: dict[str, None] = {}
    for header in headers:
        for name in _QUOTED_INCLUDE.findall(header.text):
            beside = posixpath.normpath(posixpath.join(posixpath.dirname(header.path), name))
            if beside not in shown and not any(f"/{path}".endswith(f"/{name}") for path in shown):
                missing[name] = None
    return tuple(missing)


def _read(root: Path, source: Path, rel: str, node_id: str) -> str:
    candidate = _inside(root, source, rel, f"upstream file {rel} (node {node_id})")
    if not candidate.is_file():
        raise InterfaceError(f"upstream file {rel} (node {node_id}) is not in the source {source}")
    if candidate.suffix in _C_SOURCES:
        return _C_SOURCE
    if candidate.suffix != ".py" and candidate.suffix not in _HEADERS:
        return _NOT_PYTHON
    try:
        text = candidate.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as problem:
        raise InterfaceError(f"upstream file {rel} cannot be read: {problem}") from None
    return text if candidate.suffix in _HEADERS else extract(text, rel)


def _public(name: str) -> bool:
    return not name.startswith("_")


def _docstring(node: ast.AST, indent: str) -> list[str]:
    text = ast.get_docstring(node)
    first = text.strip().splitlines()[0] if text and text.strip() else ""
    return [f'{indent}"""{first}"""'] if first else []


def _function(node: ast.FunctionDef | ast.AsyncFunctionDef, indent: str) -> list[str]:
    head = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    lines = [f"{indent}@{ast.unparse(d)}" for d in node.decorator_list]
    lines.append(f"{indent}{head} {node.name}({ast.unparse(node.args)}){returns}")
    return lines + _docstring(node, indent + "    ")


def _class(node: ast.ClassDef) -> list[str]:
    bases = ", ".join(ast.unparse(b) for b in [*node.bases, *node.keywords])
    lines = [f"@{ast.unparse(d)}" for d in node.decorator_list]
    lines.append(f"class {node.name}({bases}):" if bases else f"class {node.name}:")
    lines += _docstring(node, "    ")
    for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and _public(item.target.id):
            lines.append(f"    {item.target.id}: {ast.unparse(item.annotation)}")
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                _public(item.name) or item.name == "__init__"):
            lines += _function(item, "    ")
    return lines


def _constant(node: ast.Assign | ast.AnnAssign) -> str:
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    if len(targets) != 1 or not isinstance(targets[0], ast.Name) or not _public(targets[0].id):
        return ""
    name = targets[0].id
    annotation = f": {ast.unparse(node.annotation)}" if isinstance(node, ast.AnnAssign) else ""
    if node.value is None:
        return f"{name}{annotation}"
    value = ast.unparse(node.value)
    if len(value) > _SHORT_VALUE:
        return f"{name}{annotation} = ...  # value not shown: {len(value)} characters"
    return f"{name}{annotation} = {value}"
