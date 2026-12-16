"""The provider seam: every model call is one `complete(request) -> response`.

The stages only ever see this contract, so a scripted fake, a replay from disk and
a real model are interchangeable. A request cannot be built without its bounds:
an output limit, a thinking budget and a timeout.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

STOP_REASONS = ("end", "max_tokens", "refusal")


class ProviderError(Exception):
    """A request, a response or a provider's own state is not usable."""


@dataclass(frozen=True)
class Request:
    """One model call. Inputs are text; every bound is stated by the caller."""

    model: str
    system: str
    prompt: str
    max_tokens: int
    thinking_budget: int
    timeout_s: float

    def __post_init__(self) -> None:
        problems = [message for failed, message in (
            (not self.model, "no model named"),
            (not self.prompt.strip(), "the prompt is blank"),
            (self.max_tokens <= 0, f"max_tokens must be above 0, got {self.max_tokens}"),
            (self.thinking_budget < 0, f"thinking_budget cannot be negative, got {self.thinking_budget}"),
            (not math.isfinite(self.timeout_s) or self.timeout_s <= 0,
             f"timeout_s must be a finite number above 0, got {self.timeout_s}"),
        ) if failed]
        if problems:
            raise ProviderError("request refused: " + "; ".join(problems))

    def key(self) -> str:
        """A hash of everything that can change the answer.

        The timeout is left out: it bounds the wait, not the content.
        """
        content = {name: value for name, value in asdict(self).items() if name != "timeout_s"}
        canonical = json.dumps(content, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Usage:
    """What one call consumed."""

    input_tokens: int
    output_tokens: int
    thinking_tokens: int

    def __post_init__(self) -> None:
        if min(self.input_tokens, self.output_tokens, self.thinking_tokens) < 0:
            raise ProviderError(f"usage cannot be negative: {self}")


@dataclass(frozen=True)
class Response:
    """`replayed` is true when the text came from disk and no model was asked."""

    text: str
    usage: Usage
    stop_reason: str = "end"
    replayed: bool = False

    def __post_init__(self) -> None:
        if self.stop_reason not in STOP_REASONS:
            raise ProviderError(
                f"unknown stop reason {self.stop_reason!r} (known: {', '.join(STOP_REASONS)})")


class Provider(Protocol):
    def complete(self, request: Request) -> Response: ...


class FakeProvider:
    """Returns scripted answers in order and records what it was asked. For tests."""

    def __init__(self, answers: Iterable[str | Response]) -> None:
        self._answers = list(answers)
        self.requests: list[Request] = []

    def complete(self, request: Request) -> Response:
        self.requests.append(request)
        if len(self.requests) > len(self._answers):
            raise ProviderError(
                f"the script has {len(self._answers)} answer(s); this is call {len(self.requests)}")
        answer = self._answers[len(self.requests) - 1]
        return answer if isinstance(answer, Response) else Response(answer, Usage(0, 0, 0))


class ReplayProvider:
    """Answers a request it has seen before from disk, without asking again.

    One file per request, named by the request's key. A file is written once and
    never rewritten; one that cannot be trusted is an error, not a reason to ask.
    """

    def __init__(self, inner: Provider, cache_dir: Path) -> None:
        self._inner = inner
        self._cache_dir = Path(cache_dir)

    def complete(self, request: Request) -> Response:
        file = self._cache_dir / f"{request.key()}.json"
        if file.exists():
            return self._stored(file, request)
        response = self._inner.complete(request)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        record = {"key": request.key(), "request": asdict(request),
                  "response": {"text": response.text, "stop_reason": response.stop_reason,
                               "usage": asdict(response.usage)}}
        try:
            with file.open("x", encoding="utf-8") as handle:
                json.dump(record, handle, ensure_ascii=False, indent=2)
        except FileExistsError:
            pass  # another run stored its answer meanwhile: that record stays as it is
        return response

    @staticmethod
    def _stored(file: Path, request: Request) -> Response:
        try:
            record = json.loads(file.read_text(encoding="utf-8"))
            if record["key"] != request.key():
                raise ValueError("it was stored for a different request")
            stored = record["response"]
            return Response(text=stored["text"], usage=Usage(0, 0, 0),
                            stop_reason=stored["stop_reason"], replayed=True)
        except (ValueError, KeyError, TypeError, ProviderError) as problem:
            raise ProviderError(f"cache file {file.name} cannot be used: {problem!r}") from None
