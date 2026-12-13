"""The live provider (A5): one Messages API call per request, always behind the cap.

`anthropic_provider()` is the only way in, and it returns the provider already wrapped by
the cap. The key is read from TAILORBIRD_API_KEY and handed to the SDK
explicitly, so the SDK's own credential search never runs. The SDK's other
environment reads are closed off: the host is fixed, telemetry is off, and variables
that would add headers or log the call are refused rather than ignored.

Thinking: on the models this targets, thinking cannot be given a budget of its own and
counts toward `max_tokens`. So `max_tokens` is the bound on thinking and reply together,
and a request that asks for a separate thinking budget is refused.
"""

from __future__ import annotations

import os
from pathlib import Path

import anthropic
import httpx2

from tailorbird.provider import ProviderError, Request, Response, Usage
from tailorbird.spend import CapConfig, CappedProvider

_KEY_VARIABLE = "TAILORBIRD_API_KEY"
_HOST = "https://api.anthropic.com"
# Read by the SDK even when the key is given explicitly: one adds headers to every call,
# the other logs requests. Either would change the call without the run showing it.
_REFUSED_VARIABLES = ("ANTHROPIC_CUSTOM_HEADERS", "ANTHROPIC_LOG")
_STOP_REASONS = {"end_turn": "end", "stop_sequence": "end", "max_tokens": "max_tokens", "refusal": "refusal"}


def anthropic_provider(ledger: Path, cap: CapConfig, *, http_client: httpx2.Client | None = None) -> CappedProvider:
    """The live provider, behind the cap. `http_client` is for tests: a stub transport."""
    return CappedProvider(_Live(_client(http_client)), ledger, cap)


def _client(http_client: httpx2.Client | None) -> anthropic.Anthropic:
    key = os.environ.get(_KEY_VARIABLE, "").strip()
    if not key:
        raise ProviderError(f"no API key: set {_KEY_VARIABLE} (the provider's standard variable is never read)")
    present = [name for name in _REFUSED_VARIABLES if os.environ.get(name)]
    if present:
        raise ProviderError(f"refused while {', '.join(present)} is set: it would change or log every call unseen")
    return anthropic.Anthropic(api_key=key, base_url=_HOST, max_retries=0, open_telemetry=False,
                               http_client=http_client)


class _Live:
    def __init__(self, client: anthropic.Anthropic) -> None:
        self._client = client

    def complete(self, request: Request) -> Response:
        if request.thinking_budget:
            raise ProviderError(f"thinking_budget is {request.thinking_budget}, but thinking cannot have a budget "
                                f"of its own here: it counts toward max_tokens. Set thinking_budget = 0.")
        try:
            message = self._client.messages.create(
                model=request.model, max_tokens=request.max_tokens, system=request.system,
                messages=[{"role": "user", "content": request.prompt}], timeout=request.timeout_s)
        except anthropic.APIStatusError as problem:
            raise ProviderError(f"the API answered {problem.status_code}: {_error_type(problem)}") from None
        except anthropic.APIError as problem:
            raise ProviderError(f"the call failed: {type(problem).__name__}") from None
        stop = _STOP_REASONS.get(message.stop_reason or "")
        if stop is None:
            raise ProviderError(f"unexpected stop reason {message.stop_reason!r}; no tools are offered, so this "
                                f"answer cannot be used")
        text = "".join(block.text for block in message.content if block.type == "text")
        return Response(text=text, usage=_usage(message.usage), stop_reason=stop)


def _usage(usage: anthropic.types.Usage) -> Usage:
    """`output_tokens` already includes thinking (the Console agreed to the token, 20261213).

    So the answer is the difference, and the cost counts `output_tokens` once while thinking stays
    visible. Cache tokens count as input. Numbers that cannot both be true (more thinking than
    output) fall back to the safe side: nothing is subtracted, so too much is recorded, never too little.
    """
    thinking = (usage.output_tokens_details.thinking_tokens if usage.output_tokens_details else 0) or 0
    cached = (usage.cache_creation_input_tokens or 0) + (usage.cache_read_input_tokens or 0)
    answer = usage.output_tokens - thinking if thinking <= usage.output_tokens else usage.output_tokens
    return Usage(usage.input_tokens + cached, answer, thinking)


def _error_type(problem: anthropic.APIStatusError) -> str:
    """The API's error type and message, never the request: the key travels in its headers."""
    body = problem.body if isinstance(problem.body, dict) else {}
    error = body.get("error") if isinstance(body.get("error"), dict) else {}
    return f"{error.get('type', 'unknown error')}: {error.get('message', '')}".rstrip(": ")
