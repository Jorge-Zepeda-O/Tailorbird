"""The live provider (A5), against a fake transport: no network, no real key, no money.

What it must hold: the key comes only from TAILORBIRD_API_KEY; every call goes
through the cap; nothing retries on its own; every bound reaches the request;
and nothing in the environment can redirect, decorate or log the call unseen.
"""

import json
import os
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

import httpx2

from tailorbird.provider import ProviderError, Request

KEY = "sk-test-not-a-real-key-0000"
MODEL = "small-model"


def _request(**changes) -> Request:
    fields = {"model": MODEL, "system": "You write code.", "prompt": "Draft the counter.",
              "max_tokens": 2000, "thinking_budget": 0, "timeout_s": 60.0}
    return Request(**{**fields, **changes})


def _message(stop_reason="end_turn", content=None, usage=None) -> dict:
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": MODEL,
            "content": content if content is not None else [{"type": "text", "text": "the draft"}],
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": usage or {"input_tokens": 120, "output_tokens": 40}}


class Live(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.ledger = Path(holder.name) / "state" / "ledger.jsonl"
        # AMBIENT: the inherited environment, which the SDK reads for credentials, the host, extra
        # headers and logging. Defence: every ANTHROPIC_* variable is stripped and the key is a fake;
        # cases that set one do it inside this patch, and the client is built after it, so nothing
        # read earlier is reused. No network: the transport is a stub, and the suite runs offline.
        environment = {name: value for name, value in os.environ.items()
                       if not name.startswith(("ANTHROPIC_", "TAILORBIRD_"))}
        environment["TAILORBIRD_API_KEY"] = KEY
        patcher = mock.patch.dict(os.environ, environment, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.sent: list[httpx2.Request] = []
        self.answers = [httpx2.Response(200, json=_message())]

    def _handler(self, request: httpx2.Request) -> httpx2.Response:
        self.sent.append(request)
        return self.answers[min(len(self.sent), len(self.answers)) - 1]

    def _provider(self, limit="1.00"):
        from tailorbird.anthropic_provider import anthropic_provider
        from tailorbird.spend import CapConfig, Price, create_ledger

        if not self.ledger.exists():
            create_ledger(self.ledger)
        price = Price(input_usd_per_mtok=Decimal("0.10"), output_usd_per_mtok=Decimal("0.50"),
                      max_input_tokens=100_000, as_of="20261213", source="a price list")
        cap = CapConfig(monthly_limit_usd=Decimal(limit), prices={MODEL: price}, max_timeout_s=120.0)
        client = httpx2.Client(transport=httpx2.MockTransport(self._handler))
        return anthropic_provider(self.ledger, cap, http_client=client)

    def _body(self, index=0) -> dict:
        return json.loads(self.sent[index].content)


class TheKey(Live):
    # -- the key sent is TAILORBIRD_API_KEY's (SDK 2.x sends it as a bearer token) -- #
    def test_key_from_its_own_variable(self) -> None:
        self._provider().complete(_request())
        self.assertEqual(self.sent[0].headers.get("authorization"), f"Bearer {KEY}")

    # -- the provider's standard variables never win: Claude Code reads them -- #
    def test_standard_variables_ignored(self) -> None:
        os.environ["ANTHROPIC_API_KEY"] = "sk-standard-variable"
        os.environ["ANTHROPIC_AUTH_TOKEN"] = "a-bearer-token"
        self._provider().complete(_request())
        headers = self.sent[0].headers
        self.assertEqual(headers.get("authorization"), f"Bearer {KEY}")
        self.assertNotIn("sk-standard-variable", str(headers.raw))
        self.assertNotIn("a-bearer-token", str(headers.raw))

    # -- no key, no provider: refused by name, nothing sent -- #
    def test_missing_key_refused(self) -> None:
        for value in (None, "", "   "):
            with self.subTest(value=value):
                os.environ.pop("TAILORBIRD_API_KEY", None)
                if value is not None:
                    os.environ["TAILORBIRD_API_KEY"] = value
                with self.assertRaises(ProviderError) as caught:
                    self._provider()
                self.assertIn("TAILORBIRD_API_KEY", str(caught.exception))
        self.assertEqual(self.sent, [])

    # -- the key never appears in an error -- #
    def test_key_not_in_errors(self) -> None:
        self.answers = [httpx2.Response(401, json={"type": "error", "error": {
            "type": "authentication_error", "message": "invalid x-api-key"}})]
        with self.assertRaises(ProviderError) as caught:
            self._provider().complete(_request())
        self.assertNotIn(KEY, str(caught.exception))
        self.assertNotIn(KEY, repr(caught.exception))


class TheEnvironment(Live):
    # -- the host is fixed: ANTHROPIC_BASE_URL cannot send the key elsewhere -- #
    def test_host_fixed(self) -> None:
        os.environ["ANTHROPIC_BASE_URL"] = "http://127.0.0.1:9/"
        self._provider().complete(_request())
        self.assertEqual(self.sent[0].url.host, "api.anthropic.com")
        self.assertEqual(self.sent[0].url.scheme, "https")

    # -- variables that would add headers or log the call are refused, not ignored -- #
    def test_refused_variables(self) -> None:
        for name, value in (("ANTHROPIC_CUSTOM_HEADERS", "x-extra: 1"), ("ANTHROPIC_LOG", "debug")):
            with self.subTest(name):
                os.environ[name] = value
                with self.assertRaises(ProviderError) as caught:
                    self._provider()
                self.assertIn(name, str(caught.exception))
                del os.environ[name]
        self.assertEqual(self.sent, [])


class TheRequest(Live):
    # -- the bounds and the text reach the request -- #
    def test_body(self) -> None:
        self._provider().complete(_request())
        body = self._body()
        self.assertEqual(body["model"], MODEL)
        self.assertEqual(body["max_tokens"], 2000)
        self.assertEqual(body["system"], "You write code.")
        self.assertEqual(body["messages"], [{"role": "user", "content": "Draft the counter."}])

    # -- no thinking field: on these models thinking counts toward max_tokens -- #
    def test_no_thinking_field(self) -> None:
        self._provider().complete(_request())
        self.assertNotIn("thinking", self._body())

    # -- a separate thinking budget cannot be sent, so it is refused before anything is sent -- #
    def test_thinking_budget_refused(self) -> None:
        with self.assertRaises(ProviderError) as caught:
            self._provider().complete(_request(thinking_budget=1024))
        self.assertIn("thinking", str(caught.exception))
        self.assertEqual(self.sent, [])

    # -- the call's timeout is the request's -- #
    def test_timeout(self) -> None:
        self._provider().complete(_request(timeout_s=42.0))
        timeout = self.sent[0].extensions["timeout"]
        self.assertEqual(timeout["read"], 42.0)


class NoRetries(Live):
    # -- a failed call is asked once, never again on its own -- #
    def test_server_errors_not_retried(self) -> None:
        for status in (429, 500, 529):
            with self.subTest(status=status):
                self.sent.clear()
                self.answers = [httpx2.Response(status, json={"type": "error", "error": {
                    "type": "overloaded_error", "message": "busy"}})]
                with self.assertRaises(ProviderError):
                    self._provider().complete(_request())
                self.assertEqual(len(self.sent), 1)


class TheResponse(Live):
    # -- the SDK's stop reasons map onto ours; anything else is an error, not a guess -- #
    def test_stop_reasons(self) -> None:
        for given, expected in (("end_turn", "end"), ("stop_sequence", "end"),
                                ("max_tokens", "max_tokens"), ("refusal", "refusal")):
            with self.subTest(given):
                self.answers = [httpx2.Response(200, json=_message(stop_reason=given))]
                self.assertEqual(self._provider().complete(_request()).stop_reason, expected)

    def test_unknown_stop_reasons(self) -> None:
        for given in ("tool_use", "pause_turn", "model_context_window_exceeded"):
            with self.subTest(given):
                self.answers = [httpx2.Response(200, json=_message(stop_reason=given))]
                with self.assertRaises(ProviderError):
                    self._provider().complete(_request())

    # -- the text is the text blocks joined; thinking blocks are not part of it -- #
    def test_text(self) -> None:
        self.answers = [httpx2.Response(200, json=_message(content=[
            {"type": "thinking", "thinking": "hidden", "signature": "s"},
            {"type": "text", "text": "part one, "}, {"type": "text", "text": "part two"}]))]
        self.assertEqual(self._provider().complete(_request()).text, "part one, part two")

    # -- output_tokens already includes thinking (Console, 20261213: 1,639 out = answer + thinking), so the
    # -- answer is the difference and the cost counts output_tokens once; cache tokens count as input -- #
    def test_usage(self) -> None:
        self.answers = [httpx2.Response(200, json=_message(usage={
            "input_tokens": 100, "cache_creation_input_tokens": 20, "cache_read_input_tokens": 5,
            "output_tokens": 300, "output_tokens_details": {"thinking_tokens": 250}}))]
        usage = self._provider().complete(_request()).usage
        self.assertEqual((usage.input_tokens, usage.output_tokens, usage.thinking_tokens), (125, 50, 250))

    # -- the recorded cost is the Console's: the smoke run's two calls, $0.0009853 -- #
    def test_cost_matches_the_console(self) -> None:
        from tailorbird.spend import Price, cost_usd

        price = Price(input_usd_per_mtok=Decimal("0.10"), output_usd_per_mtok=Decimal("0.50"),
                      max_input_tokens=100_000, as_of="20261213", source="a price list")
        total = Decimal(0)
        for given in ({"input_tokens": 266, "output_tokens": 1214, "output_tokens_details": {"thinking_tokens": 297}},
                      {"input_tokens": 1392, "output_tokens": 425, "output_tokens_details": {"thinking_tokens": 182}}):
            self.answers = [httpx2.Response(200, json=_message(usage=given))]
            self.sent.clear()
            total += cost_usd(self._provider().complete(_request()).usage, price)
        self.assertEqual(total, Decimal("0.0009853"))

    # -- all output was thinking: the answer is 0 tokens, and thinking is counted once -- #
    def test_all_thinking(self) -> None:
        self.answers = [httpx2.Response(200, json=_message(usage={
            "input_tokens": 10, "output_tokens": 90, "output_tokens_details": {"thinking_tokens": 90}}))]
        usage = self._provider().complete(_request()).usage
        self.assertEqual((usage.output_tokens, usage.thinking_tokens), (0, 90))

    # -- numbers that cannot both be true fall back to the safe side: nothing is subtracted -- #
    def test_inconsistent_usage_safe_side(self) -> None:
        self.answers = [httpx2.Response(200, json=_message(usage={
            "input_tokens": 10, "output_tokens": 40, "output_tokens_details": {"thinking_tokens": 90}}))]
        usage = self._provider().complete(_request()).usage
        self.assertEqual((usage.output_tokens, usage.thinking_tokens), (40, 90))


class TheCap(Live):
    # -- the only way to get the provider is capped: every call is in the ledger -- #
    def test_calls_are_ledgered(self) -> None:
        self._provider().complete(_request())
        events = [json.loads(line)["event"] for line in self.ledger.read_text().splitlines()]
        self.assertEqual(events, ["reserve", "settle"])

    # -- a call the cap refuses is never sent -- #
    def test_cap_refusal_sends_nothing(self) -> None:
        with self.assertRaises(ProviderError):
            self._provider(limit="0.000001").complete(_request())
        self.assertEqual(self.sent, [])

    # -- the module offers no uncapped provider -- #
    def test_no_public_uncapped_class(self) -> None:
        import tailorbird.anthropic_provider as module

        public = {name for name in vars(module) if not name.startswith("_")
                  and getattr(vars(module)[name], "__module__", None) == module.__name__}
        self.assertEqual(public, {"anthropic_provider"})


if __name__ == "__main__":
    unittest.main()
