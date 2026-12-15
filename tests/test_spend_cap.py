"""The spend cap: a ledger, a monthly limit, and a refusal before the call."""

import fcntl
import json
import tempfile
import unittest
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from tailorbird.provider import FakeProvider, ProviderError, Request, Response, Usage

DECEMBER = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
JANUARY = datetime(2027, 1, 2, 9, 0, tzinfo=timezone.utc)


def _price(**changes):
    from tailorbird.spend import Price

    fields = {"input_usd_per_mtok": Decimal("0.10"), "output_usd_per_mtok": Decimal("0.50"),
              "max_input_tokens": 100_000, "as_of": "20261207", "source": "a price list"}
    return Price(**{**fields, **changes})


def _config(limit="1.00", **changes):
    from tailorbird.spend import CapConfig

    fields = {"monthly_limit_usd": Decimal(limit), "prices": {"small-model": _price()},
              "max_timeout_s": 120.0}
    return CapConfig(**{**fields, **changes})


def _request(**changes):
    fields = {"model": "small-model", "system": "ab", "prompt": "cdé",
              "max_tokens": 1000, "thinking_budget": 500, "timeout_s": 60.0}
    return Request(**{**fields, **changes})


def _worst(request=None):
    from tailorbird.spend import worst_case_usd

    return worst_case_usd(request or _request(), _price())


class Estimates(unittest.TestCase):
    def test_the_input_bound_counts_utf8_bytes_plus_framing(self) -> None:
        from tailorbird.spend import FRAMING_TOKENS, input_token_bound

        self.assertEqual(input_token_bound(_request()), 2 + 4 + FRAMING_TOKENS)

    def test_the_worst_case_counts_input_output_and_thinking_at_their_bounds(self) -> None:
        from tailorbird.spend import FRAMING_TOKENS

        expected = (Decimal(6 + FRAMING_TOKENS) * Decimal("0.10")
                    + Decimal(1000 + 500) * Decimal("0.50")) / Decimal(1_000_000)
        self.assertEqual(_worst(), expected)

    def test_thinking_tokens_are_billed_at_the_output_price(self) -> None:
        from tailorbird.spend import cost_usd

        self.assertEqual(cost_usd(Usage(1_000_000, 0, 0), _price()), Decimal("0.10"))
        self.assertEqual(cost_usd(Usage(0, 1_000_000, 0), _price()), Decimal("0.50"))
        self.assertEqual(cost_usd(Usage(0, 0, 1_000_000), _price()), Decimal("0.50"))

    def test_a_price_needs_positive_rates_a_date_and_a_source(self) -> None:
        from tailorbird.spend import SpendRefused

        bad = {"free input": {"input_usd_per_mtok": Decimal("0")},
               "negative output": {"output_usd_per_mtok": Decimal("-1")},
               "no size limit": {"max_input_tokens": 0},
               "no date": {"as_of": ""},
               "no source": {"source": " "}}
        for label, change in bad.items():
            with self.subTest(case=label), self.assertRaises(SpendRefused):
                _price(**change)

    def test_a_request_without_a_timeout_or_thinking_bound_cannot_even_be_built(self) -> None:
        for change in ({"timeout_s": 0}, {"thinking_budget": -1}, {"max_tokens": 0}):
            with self.subTest(change=change), self.assertRaises(ProviderError):
                _request(**change)


class LedgerFile(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.home = Path(holder.name)

    def test_a_new_ledger_is_empty_and_totals_zero(self) -> None:
        from tailorbird.spend import create_ledger, month_total_usd

        ledger = self.home / "state" / "ledger.jsonl"
        create_ledger(ledger)
        self.assertEqual((ledger.read_text(), month_total_usd(ledger, "2026-12")), ("", Decimal(0)))

    def test_creating_over_an_existing_ledger_is_refused_and_leaves_it_alone(self) -> None:
        from tailorbird.spend import SpendRefused, create_ledger

        ledger = self.home / "ledger.jsonl"
        ledger.write_text("history\n")
        with self.assertRaises(SpendRefused):
            create_ledger(ledger)
        self.assertEqual(ledger.read_text(), "history\n")

    def test_a_ledger_inside_a_repository_is_refused_at_any_depth(self) -> None:
        from tailorbird.spend import SpendRefused, create_ledger

        (self.home / "repo" / ".git").mkdir(parents=True)
        for inside in ("repo/ledger.jsonl", "repo/deep/er/ledger.jsonl"):
            with self.subTest(path=inside), self.assertRaises(SpendRefused):
                create_ledger(self.home / inside)
            self.assertFalse((self.home / inside).exists())

    def test_a_worktree_counts_as_a_repository(self) -> None:
        # A16: in a worktree or a submodule, `.git` is a file that points at the repository.
        from tailorbird.spend import SpendRefused, create_ledger

        (self.home / "worktree").mkdir()
        (self.home / "worktree" / ".git").write_text("gitdir: /elsewhere/.git/worktrees/w\n", encoding="utf-8")
        with self.assertRaises(SpendRefused):
            create_ledger(self.home / "worktree" / "ledger.jsonl")
        self.assertFalse((self.home / "worktree" / "ledger.jsonl").exists())


class Cap(unittest.TestCase):
    def setUp(self) -> None:
        from tailorbird.spend import create_ledger

        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.home = Path(holder.name)
        self.ledger = self.home / "ledger.jsonl"
        create_ledger(self.ledger)
        self.now = DECEMBER

    def _capped(self, inner, config=None, ledger=None):
        from tailorbird.spend import CappedProvider

        return CappedProvider(inner, ledger or self.ledger, config or _config(), now=lambda: self.now)

    def _total(self, month="2026-12"):
        from tailorbird.spend import month_total_usd

        return month_total_usd(self.ledger, month)

    def _events(self):
        return [json.loads(line) for line in self.ledger.read_text().splitlines()]

    def _assert_refused_before_the_call(self, config=None, request=None, ledger=None):
        from tailorbird.spend import SpendRefused

        inner = FakeProvider(["must not be reached"])
        target = ledger or self.ledger
        before = target.read_bytes() if target.exists() else None
        with self.assertRaises(SpendRefused) as caught:
            self._capped(inner, config, ledger).complete(request or _request())
        self.assertEqual(inner.requests, [])
        self.assertEqual(target.read_bytes() if target.exists() else None, before)
        return str(caught.exception)

    # --- the normal path

    def test_a_call_under_the_limit_goes_through_and_returns_the_response(self) -> None:
        scripted = Response("ok", Usage(100, 50, 20))
        inner = FakeProvider([scripted])
        self.assertIs(self._capped(inner).complete(_request()), scripted)
        self.assertEqual(inner.requests, [_request()])

    def test_the_ledger_gets_a_reservation_then_the_actual_cost(self) -> None:
        from tailorbird.spend import cost_usd

        self._capped(FakeProvider([Response("ok", Usage(100, 50, 20))])).complete(_request())
        reserve, settle = self._events()
        self.assertEqual((reserve["event"], Decimal(reserve["usd"]), reserve["month"], reserve["model"]),
                         ("reserve", _worst(), "2026-12", "small-model"))
        self.assertEqual((settle["event"], settle["reserve"], settle["stop_reason"]),
                         ("settle", reserve["n"], "end"))
        self.assertEqual(Decimal(settle["usd"]), cost_usd(Usage(100, 50, 20), _price()))
        self.assertEqual(settle["usage"],
                         {"input_tokens": 100, "output_tokens": 50, "thinking_tokens": 20})

    def test_a_settled_call_counts_at_its_actual_cost_not_the_reservation(self) -> None:
        from tailorbird.spend import cost_usd

        self._capped(FakeProvider([Response("ok", Usage(100, 50, 20))])).complete(_request())
        self.assertEqual(self._total(), cost_usd(Usage(100, 50, 20), _price()))

    def test_the_ledger_holds_no_prompt_text(self) -> None:
        request = _request(system="SECRET-SYSTEM", prompt="SECRET-PROMPT")
        self._capped(FakeProvider(["SECRET-ANSWER"])).complete(request)
        self.assertNotIn("SECRET", self.ledger.read_text())

    # --- refusals before the call

    def test_over_the_limit_is_refused_before_any_provider_call(self) -> None:
        message = self._assert_refused_before_the_call(_config(limit="0.0001"))
        self.assertIn("0.0001", message)

    def test_the_thinking_budget_alone_can_push_a_call_over(self) -> None:
        limit = str(_worst(_request(thinking_budget=0)))
        self._capped(FakeProvider(["fits"]), _config(limit=limit)).complete(_request(thinking_budget=0))
        with tempfile.TemporaryDirectory() as other:
            from tailorbird.spend import create_ledger

            fresh = Path(other) / "ledger.jsonl"
            create_ledger(fresh)
            self._assert_refused_before_the_call(_config(limit=limit), _request(thinking_budget=1),
                                                 ledger=fresh)

    def test_a_worst_case_equal_to_what_is_left_is_allowed_one_step_more_is_not(self) -> None:
        exact = _worst()
        self._capped(FakeProvider(["fits"]), _config(limit=str(exact))).complete(_request())
        with tempfile.TemporaryDirectory() as other:
            from tailorbird.spend import create_ledger

            fresh = Path(other) / "ledger.jsonl"
            create_ledger(fresh)
            self._assert_refused_before_the_call(
                _config(limit=str(exact - Decimal("0.000000001"))), ledger=fresh)

    def test_earlier_spend_this_month_counts_against_the_next_call(self) -> None:
        from tailorbird.spend import cost_usd

        spent = cost_usd(Usage(1000, 1000, 0), _price())
        config = _config(limit=str(spent + _worst() - Decimal("0.000000001")))
        self._capped(FakeProvider([Response("first", Usage(1000, 1000, 0))]), config).complete(_request())
        self._assert_refused_before_the_call(config)

    def test_last_months_spend_does_not_count(self) -> None:
        config = _config(limit=str(_worst()))
        self._capped(FakeProvider([Response("dec", Usage(1000, 1000, 400))]), config).complete(_request())
        self.now = JANUARY
        self._capped(FakeProvider(["jan"]), config).complete(_request())
        self.assertEqual(self._events()[-2]["month"], "2027-01")

    def test_a_call_that_never_reported_back_counts_at_its_worst_case(self) -> None:
        with self.assertRaises(ProviderError):
            self._capped(FakeProvider([])).complete(_request())
        self.assertEqual(self._total(), _worst())
        self.assertEqual([e["event"] for e in self._events()], ["reserve"])

    def test_no_ledger_no_call(self) -> None:
        message = self._assert_refused_before_the_call(ledger=self.home / "missing.jsonl")
        self.assertIn("missing.jsonl", message)
        self.assertFalse((self.home / "missing.jsonl").exists())

    def test_a_ledger_inside_a_repository_is_refused(self) -> None:
        (self.home / "repo" / ".git").mkdir(parents=True)
        inside = self.home / "repo" / "ledger.jsonl"
        inside.write_text("")
        self._assert_refused_before_the_call(ledger=inside)

    def test_a_ledger_that_cannot_be_read_line_by_line_is_refused(self) -> None:
        broken = {
            "not json": "{nope\n",
            "not an object": "[1, 2]\n",
            "unknown event": '{"event": "gift", "n": 1, "month": "2026-12", "usd": "0"}\n',
            "amount is not a number": '{"event": "reserve", "n": 1, "month": "2026-12", "usd": "lots"}\n',
            "negative amount": '{"event": "reserve", "n": 1, "month": "2026-12", "usd": "-5"}\n',
            "amount missing": '{"event": "reserve", "n": 1, "month": "2026-12"}\n',
            "infinite amount, even in another month":
                '{"event": "reserve", "n": 1, "month": "2020-01", "usd": "Infinity"}\n',
            "reservation without a month": '{"event": "reserve", "n": 1, "usd": "0.1"}\n',
            "reservation number is text": '{"event": "reserve", "n": "1", "month": "2026-12", "usd": "0.1"}\n',
            "settles nothing": '{"event": "settle", "reserve": 9, "usd": "0.1"}\n',
        }
        for label, content in broken.items():
            with self.subTest(case=label):
                self.ledger.write_text(content)
                self._assert_refused_before_the_call()

    def test_a_ledger_held_by_another_run_is_refused(self) -> None:
        with self.ledger.open("r+") as other_run:
            fcntl.flock(other_run, fcntl.LOCK_EX)
            self._assert_refused_before_the_call()

    def test_a_model_without_a_price_is_refused(self) -> None:
        message = self._assert_refused_before_the_call(request=_request(model="mystery-model"))
        self.assertIn("mystery-model", message)

    def test_a_timeout_above_the_ceiling_is_refused_at_the_ceiling_it_is_fine(self) -> None:
        self._assert_refused_before_the_call(request=_request(timeout_s=120.5))
        self._capped(FakeProvider(["ok"])).complete(_request(timeout_s=120.0))

    def test_a_prompt_larger_than_the_price_covers_is_refused(self) -> None:
        from tailorbird.spend import FRAMING_TOKENS

        small = _config(prices={"small-model": _price(max_input_tokens=FRAMING_TOKENS + 6)})
        self._capped(FakeProvider(["fits"]), small).complete(_request())
        self._assert_refused_before_the_call(small, _request(prompt="cdé!"))

    # --- no retries

    def test_a_refusal_is_recorded_and_returned_and_nothing_is_asked_twice(self) -> None:
        refusal = Response("", Usage(100, 0, 0), stop_reason="refusal")
        inner = FakeProvider([refusal, "a retry would land here"])
        self.assertIs(self._capped(inner).complete(_request()), refusal)
        self.assertEqual(len(inner.requests), 1)
        self.assertEqual(self._events()[-1]["stop_reason"], "refusal")

    def test_numbering_continues_across_calls_and_provider_objects(self) -> None:
        for _ in range(2):
            self._capped(FakeProvider(["ok"])).complete(_request())
        self.assertEqual([(e["event"], e.get("n", e.get("reserve"))) for e in self._events()],
                         [("reserve", 1), ("settle", 1), ("reserve", 2), ("settle", 2)])

    # --- what got past the cap: the command line's exit 2 vs 3 reads this

    def test_passed_counts_calls_handed_to_the_provider(self) -> None:
        capped = self._capped(FakeProvider(["one", "two"]))
        self.assertEqual(capped.passed, 0)
        capped.complete(_request())
        capped.complete(_request())
        self.assertEqual(capped.passed, 2)

    def test_passed_counts_a_call_that_failed_in_the_provider(self) -> None:
        capped = self._capped(FakeProvider([]))
        with self.assertRaises(ProviderError):
            capped.complete(_request())
        self.assertEqual(capped.passed, 1)

    def test_passed_does_not_count_a_refused_call(self) -> None:
        capped = self._capped(FakeProvider(["never"]), _config(limit="0.000001"))
        with self.assertRaises(ProviderError):
            capped.complete(_request())
        self.assertEqual(capped.passed, 0)


if __name__ == "__main__":
    unittest.main()
