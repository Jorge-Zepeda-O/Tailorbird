"""The spend cap: no model call happens without passing it.

Before a call, its worst-case cost is reserved in a ledger file; the call is refused
if that would take the month over its limit. After the call, the actual cost is
recorded against the reservation. A call that never reports back keeps counting at
its worst case, so a crash can only make the cap stricter.

The cap fails closed: a ledger that is missing, busy, unreadable or inside a
repository means no call.
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

from tailorbird.provider import Provider, ProviderError, Request, Response, Usage

# Tokens allowed for the message framing around the text, on top of its bytes.
FRAMING_TOKENS = 200
_PER_MTOK = Decimal(1_000_000)


class SpendRefused(ProviderError):
    """The cap will not let this call happen, or cannot tell whether it may."""


@dataclass(frozen=True)
class Price:
    """What one model costs, in US dollars per million tokens, and where that was read.

    Thinking tokens are billed at the output price. The price holds for prompts up
    to `max_input_tokens`; a larger prompt is refused instead of guessed at.
    """

    input_usd_per_mtok: Decimal
    output_usd_per_mtok: Decimal
    max_input_tokens: int
    as_of: str
    source: str

    def __post_init__(self) -> None:
        problems = [message for failed, message in (
            (self.input_usd_per_mtok <= 0, "the input price must be above 0"),
            (self.output_usd_per_mtok <= 0, "the output price must be above 0"),
            (self.max_input_tokens <= 0, "max_input_tokens must be above 0"),
            (not self.as_of.strip(), "no date"),
            (not self.source.strip(), "no source"),
        ) if failed]
        if problems:
            raise SpendRefused("price refused: " + "; ".join(problems))


@dataclass(frozen=True)
class CapConfig:
    monthly_limit_usd: Decimal
    prices: Mapping[str, Price]
    max_timeout_s: float


def input_token_bound(request: Request) -> int:
    """An upper bound on the request's input tokens: a token is at least one byte."""
    text_bytes = len(request.system.encode("utf-8")) + len(request.prompt.encode("utf-8"))
    return text_bytes + FRAMING_TOKENS


def worst_case_usd(request: Request, price: Price) -> Decimal:
    """The most this call can cost: input, output and thinking, each at its bound."""
    bound = Usage(input_token_bound(request), request.max_tokens, request.thinking_budget)
    return cost_usd(bound, price)


def cost_usd(usage: Usage, price: Price) -> Decimal:
    billed_as_output = usage.output_tokens + usage.thinking_tokens
    return (usage.input_tokens * price.input_usd_per_mtok
            + billed_as_output * price.output_usd_per_mtok) / _PER_MTOK


def create_ledger(path: Path) -> None:
    """Create an empty ledger. Never replaces one that exists."""
    path = Path(path)
    _refuse_inside_a_repository(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.open("x", encoding="utf-8").close()
    except FileExistsError:
        raise SpendRefused(f"ledger {path} already exists and is left as it is") from None


def month_total_usd(path: Path, month: str) -> Decimal:
    """What the month (`YYYY-MM`) has cost so far, unsettled reservations included."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as problem:
        raise SpendRefused(f"ledger {path} cannot be read: {problem}") from None
    return _month_total(_entries(text, path), month)


class CappedProvider:
    """Wraps a provider so that every call passes the cap first. It never retries."""

    def __init__(self, inner: Provider, ledger: Path, config: CapConfig,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self._inner = inner
        self._ledger = Path(ledger)
        self._config = config
        self._now = now
        self.passed = 0  # calls the cap let through to the provider, whether or not they then succeeded

    def complete(self, request: Request) -> Response:
        price = self._price_for(request)
        number = self._reserve(request, worst_case_usd(request, price))
        self.passed += 1
        response = self._inner.complete(request)
        self._append({"event": "settle", "reserve": number, "at": self._now().isoformat(),
                      "usd": str(cost_usd(response.usage, price)),
                      "usage": asdict(response.usage), "stop_reason": response.stop_reason})
        return response

    def _price_for(self, request: Request) -> Price:
        price = self._config.prices.get(request.model)
        if price is None:
            raise SpendRefused(f"no price is configured for model {request.model!r}")
        if not request.timeout_s <= self._config.max_timeout_s:  # written so a NaN on either side refuses
            raise SpendRefused(f"timeout {request.timeout_s}s is above the ceiling of "
                               f"{self._config.max_timeout_s}s")
        if input_token_bound(request) > price.max_input_tokens:
            raise SpendRefused(f"the prompt may reach {input_token_bound(request)} tokens; the "
                               f"price only covers {price.max_input_tokens}")
        return price

    def _reserve(self, request: Request, worst: Decimal) -> int:
        """Check the month and write the reservation, as one step under the file's lock."""
        _refuse_inside_a_repository(self._ledger)
        moment = self._now()
        month = moment.strftime("%Y-%m")
        try:
            handle = self._ledger.open("r+", encoding="utf-8")
        except OSError as problem:
            raise SpendRefused(f"no usable ledger at {self._ledger} ({problem}); no ledger, "
                               f"no call") from None
        with handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SpendRefused(f"ledger {self._ledger} is in use by another run") from None
            entries = _entries(handle.read(), self._ledger)
            spent = _month_total(entries, month)
            limit = self._config.monthly_limit_usd
            if spent + worst > limit:
                raise SpendRefused(f"this call could cost up to ${worst}; {month} has used "
                                   f"${spent} of its ${limit} limit")
            number = 1 + max((e["n"] for e in entries if e["event"] == "reserve"), default=0)
            _write_line(handle, {"event": "reserve", "n": number, "month": month,
                                 "at": moment.isoformat(), "model": request.model,
                                 "usd": str(worst)})
        return number

    def _append(self, entry: dict) -> None:
        with self._ledger.open("a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            _write_line(handle, entry)


def _write_line(handle, entry: dict) -> None:
    handle.write(json.dumps(entry) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _refuse_inside_a_repository(path: Path) -> None:
    for folder in path.resolve().parents:
        if (folder / ".git").exists():
            raise SpendRefused(f"ledger {path} would sit inside the repository at {folder}")


def _entries(text: str, path: Path) -> list[dict]:
    """Every ledger line, checked. One line that cannot be trusted refuses the whole file."""
    entries: list[dict] = []
    reserved: set[int] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        try:
            entry = json.loads(line)
            amount = Decimal(entry["usd"])
            if not amount.is_finite() or amount < 0:
                raise ValueError("the amount is not a plain non-negative number")
            if entry["event"] == "reserve":
                if not isinstance(entry["n"], int) or not isinstance(entry["month"], str):
                    raise ValueError("a reservation needs a number and a month")
                reserved.add(entry["n"])
            elif entry["event"] == "settle":
                if entry["reserve"] not in reserved:
                    raise ValueError("it settles a reservation that is not above it")
            else:
                raise ValueError(f"unknown event {entry['event']!r}")
        except (ValueError, KeyError, TypeError, InvalidOperation) as problem:
            raise SpendRefused(f"ledger {path}, line {number} cannot be trusted: {problem!r}") from None
        entries.append(entry)
    return entries


def _month_total(entries: list[dict], month: str) -> Decimal:
    """A reservation counts at its settled cost once it has one, at its worst case until then."""
    settled = {e["reserve"]: Decimal(e["usd"]) for e in entries if e["event"] == "settle"}
    return sum((settled.get(e["n"], Decimal(e["usd"]))
                for e in entries if e["event"] == "reserve" and e["month"] == month), Decimal(0))
