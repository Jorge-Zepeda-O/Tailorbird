"""The config file: the monthly limit, the timeout ceiling, the prices, and each stage's bounds.

Every value is stated in the file; nothing has a default. The file is checked
whole when it is loaded, and every problem is listed at once, so a run that
would be refused at its first call is refused before it starts.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from tailorbird.coder import CoderSettings
from tailorbird.spend import CapConfig, Price, SpendRefused
from tailorbird.synthesizer import SynthSettings

_TOP = ("monthly_limit_usd", "max_timeout_s", "coder", "summary", "prices", "boundary_patterns", "allowed_handles")
_STAGE = ("model", "max_tokens", "thinking_budget", "timeout_s")
_PRICE = ("input_usd_per_mtok", "output_usd_per_mtok", "max_input_tokens", "as_of", "source")


class ConfigError(ValueError):
    """The config file cannot be used; no model was asked."""


@dataclass(frozen=True)
class Config:
    cap: CapConfig
    coder: CoderSettings
    synth: SynthSettings
    # The optional keys: lists the run line may add to (A13, A15).
    boundary_patterns: tuple[Path, ...] = ()
    allowed_handles: tuple[Path, ...] = ()


def load_config(path: Path) -> Config:
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as problem:
        raise ConfigError(f"config {path} cannot be read: {problem}") from None
    except tomllib.TOMLDecodeError as problem:
        raise ConfigError(f"config {path} is not TOML: {problem}") from None
    problems: list[str] = []
    config = _parse(data, problems, path.parent)
    if problems or config is None:
        raise ConfigError(f"config {path} refused:\n" + "\n".join(f"- {p}" for p in problems))
    return config


def _parse(data: dict[str, Any], problems: list[str], folder: Path) -> Config | None:
    _keys(data, _TOP, "the file", problems)
    boundary = _paths(data, "boundary_patterns", folder, problems)
    allowed = _paths(data, "allowed_handles", folder, problems)
    limit = _decimal(data, "monthly_limit_usd", "the file", problems)
    if limit is not None and limit <= 0:
        problems.append(f"monthly_limit_usd must be above 0, got {limit}")
    ceiling = _number(data, "max_timeout_s", "the file", problems)
    prices = _prices(data.get("prices"), problems)
    stages = {name: _stage(data.get(name), name, prices, ceiling, problems) for name in ("coder", "summary")}
    if problems or limit is None or ceiling is None or None in stages.values():
        return None
    coder, summary = stages["coder"], stages["summary"]
    return Config(cap=CapConfig(monthly_limit_usd=limit, prices=prices, max_timeout_s=float(ceiling)),
                  coder=CoderSettings(**coder), synth=SynthSettings(**summary), boundary_patterns=boundary,
                  allowed_handles=allowed)


def _paths(data: dict[str, Any], key: str, folder: Path, problems: list[str]) -> tuple[Path, ...]:
    """One path or a list; `~` is the home folder, and a relative path is read from the config's folder."""
    if key not in data:
        return ()
    raw = data[key]
    paths = [raw] if isinstance(raw, str) else raw
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p for p in paths):
        problems.append(f"{key} must be a path or a non-empty list of paths, got {raw!r}")
        return ()
    return tuple(folder / Path(p).expanduser() for p in paths)


def _prices(table: Any, problems: list[str]) -> dict[str, Price]:
    if not isinstance(table, dict) or not table:
        problems.append("[prices] is missing: at least one model needs a dated price")
        return {}
    prices = {}
    for model, raw in table.items():
        where = f"[prices.{model}]"
        if not isinstance(raw, dict):
            problems.append(f"{where} must be a table")
            continue
        before = len(problems)
        _keys(raw, _PRICE, where, problems)
        values = (_decimal(raw, "input_usd_per_mtok", where, problems),
                  _decimal(raw, "output_usd_per_mtok", where, problems),
                  _integer(raw, "max_input_tokens", where, problems),
                  _text(raw, "as_of", where, problems), _text(raw, "source", where, problems))
        if len(problems) > before:
            continue
        try:
            prices[model] = Price(*values)
        except SpendRefused as refused:
            problems.append(f"{where}: {refused}")
    return prices


def _stage(table: Any, name: str, prices: dict[str, Price], ceiling: float | None,
           problems: list[str]) -> dict[str, Any] | None:
    where = f"[{name}]"
    if not isinstance(table, dict):
        problems.append(f"{where} is missing: {', '.join(_STAGE)}")
        return None
    before = len(problems)
    _keys(table, _STAGE, where, problems)
    stage = {"model": _text(table, "model", where, problems),
             "max_tokens": _integer(table, "max_tokens", where, problems),
             "thinking_budget": _integer(table, "thinking_budget", where, problems),
             "timeout_s": _number(table, "timeout_s", where, problems)}
    if len(problems) > before:
        return None
    if stage["model"] not in prices and prices:
        problems.append(f"{where} model {stage['model']!r} has no price in [prices]")
    if ceiling is not None and stage["timeout_s"] > ceiling:
        problems.append(f"{where} timeout_s {stage['timeout_s']} is above the ceiling max_timeout_s {ceiling}")
    stage["timeout_s"] = float(stage["timeout_s"])
    return stage if len(problems) == before else None


def _keys(table: dict[str, Any], known: tuple[str, ...], where: str, problems: list[str]) -> None:
    for key in table:
        if key not in known:
            problems.append(f"{where}: unknown key {key!r} (known: {', '.join(known)})")


def _present(table: dict[str, Any], key: str, where: str, problems: list[str]) -> bool:
    if key not in table:
        problems.append(f"{where}: {key} is missing")
        return False
    return True


def _decimal(table: dict[str, Any], key: str, where: str, problems: list[str]) -> Decimal | None:
    """Money is read from its text, so `0.1` stays 0.1 and never becomes a binary float."""
    if not _present(table, key, where, problems):
        return None
    raw = table[key]
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
        problems.append(f"{where}: {key} must be a number, got {raw!r}")
        return None
    try:
        value = Decimal(str(raw))
    except InvalidOperation:
        problems.append(f"{where}: {key} must be a number, got {raw!r}")
        return None
    if not value.is_finite():
        problems.append(f"{where}: {key} must be a finite number, got {raw!r}")
        return None
    return value


def _integer(table: dict[str, Any], key: str, where: str, problems: list[str]) -> int | None:
    if not _present(table, key, where, problems):
        return None
    raw = table[key]
    if isinstance(raw, bool) or not isinstance(raw, int):
        problems.append(f"{where}: {key} must be a whole number, got {raw!r}")
        return None
    return raw


def _number(table: dict[str, Any], key: str, where: str, problems: list[str]) -> float | None:
    if not _present(table, key, where, problems):
        return None
    raw = table[key]
    # A26: TOML reads `inf` and `nan` as floats; neither bounds anything, and a NaN passes every comparison.
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw <= 0:
        problems.append(f"{where}: {key} must be a finite number of seconds above 0, got {raw!r}")
        return None
    return raw


def _text(table: dict[str, Any], key: str, where: str, problems: list[str]) -> str | None:
    if not _present(table, key, where, problems):
        return None
    raw = table[key]
    if not isinstance(raw, str):
        problems.append(f"{where}: {key} must be text, got {raw!r}")
        return None
    return raw
