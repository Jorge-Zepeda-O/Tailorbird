"""The provider seam: one request/response contract, a fake and a replay provider."""

import json
import tempfile
import unittest
from pathlib import Path


def _request(**changes):
    from tailorbird.provider import Request

    fields = {"model": "small-model", "system": "You write code.", "prompt": "Write a timer.",
              "max_tokens": 2000, "thinking_budget": 1000, "timeout_s": 60.0}
    return Request(**{**fields, **changes})


def _response(text="done", **changes):
    from tailorbird.provider import Response, Usage

    return Response(text=text, usage=changes.pop("usage", Usage(120, 40, 10)), **changes)


def _fake(*answers):
    from tailorbird.provider import FakeProvider

    return FakeProvider(answers)


class RequestBounds(unittest.TestCase):
    def test_a_request_without_a_real_bound_cannot_be_built(self) -> None:
        from tailorbird.provider import ProviderError

        refused = {
            "no output bound": {"max_tokens": 0},
            "negative output bound": {"max_tokens": -1},
            "negative thinking budget": {"thinking_budget": -1},
            "no timeout": {"timeout_s": 0},
            "negative timeout": {"timeout_s": -5.0},
            "no model": {"model": ""},
            "blank prompt": {"prompt": "  \n"},
        }
        for label, change in refused.items():
            with self.subTest(case=label), self.assertRaises(ProviderError):
                _request(**change)

    def test_every_bound_must_be_stated(self) -> None:
        from tailorbird.provider import Request

        for missing in ("max_tokens", "thinking_budget", "timeout_s"):
            fields = {"model": "m", "system": "", "prompt": "p", "max_tokens": 1,
                      "thinking_budget": 0, "timeout_s": 1.0}
            del fields[missing]
            with self.subTest(missing=missing), self.assertRaises(TypeError):
                Request(**fields)

    def test_no_thinking_and_no_system_text_are_allowed(self) -> None:
        request = _request(thinking_budget=0, system="")
        self.assertEqual((request.thinking_budget, request.system), (0, ""))


class RequestKey(unittest.TestCase):
    def test_equal_requests_have_one_key_of_64_hex_digits(self) -> None:
        key = _request().key()
        self.assertEqual(key, _request().key())
        self.assertRegex(key, r"^[0-9a-f]{64}$")

    def test_anything_that_can_change_the_answer_changes_the_key(self) -> None:
        base = _request().key()
        changes = {"model": "other-model", "system": "You write tests.", "prompt": "Write a bell.",
                   "max_tokens": 2001, "thinking_budget": 0}
        for field, value in changes.items():
            with self.subTest(field=field):
                self.assertNotEqual(_request(**{field: value}).key(), base)

    def test_the_timeout_does_not_change_the_key(self) -> None:
        self.assertEqual(_request(timeout_s=5.0).key(), _request(timeout_s=600.0).key())

    def test_text_moved_between_system_and_prompt_is_a_different_request(self) -> None:
        self.assertNotEqual(_request(system="ab", prompt="c").key(),
                            _request(system="a", prompt="bc").key())


class ResponseShape(unittest.TestCase):
    def test_stop_reason_defaults_to_end_and_takes_the_three_known_values(self) -> None:
        self.assertEqual(_response().stop_reason, "end")
        for reason in ("end", "max_tokens", "refusal"):
            with self.subTest(reason=reason):
                self.assertEqual(_response(stop_reason=reason).stop_reason, reason)

    def test_an_unknown_stop_reason_is_refused(self) -> None:
        from tailorbird.provider import ProviderError

        with self.assertRaises(ProviderError):
            _response(stop_reason="tired")

    def test_usage_cannot_be_negative(self) -> None:
        from tailorbird.provider import ProviderError, Usage

        for counts in ((-1, 0, 0), (0, -1, 0), (0, 0, -1)):
            with self.subTest(counts=counts), self.assertRaises(ProviderError):
                Usage(*counts)

    def test_a_fresh_response_is_not_a_replay(self) -> None:
        self.assertFalse(_response().replayed)


class Fake(unittest.TestCase):
    def test_answers_come_back_in_the_scripted_order(self) -> None:
        fake = _fake("first", "second")
        self.assertEqual([fake.complete(_request()).text, fake.complete(_request()).text],
                         ["first", "second"])

    def test_a_plain_string_answer_costs_nothing_and_ends_normally(self) -> None:
        from tailorbird.provider import Usage

        response = _fake("hello").complete(_request())
        self.assertEqual((response.usage, response.stop_reason), (Usage(0, 0, 0), "end"))

    def test_a_scripted_response_is_returned_as_given(self) -> None:
        scripted = _response("no", stop_reason="refusal")
        self.assertIs(_fake(scripted).complete(_request()), scripted)

    def test_every_request_is_recorded_in_order(self) -> None:
        fake = _fake("a", "b")
        first, second = _request(prompt="one"), _request(prompt="two")
        fake.complete(first)
        fake.complete(second)
        self.assertEqual(fake.requests, [first, second])

    def test_an_exhausted_script_is_an_error_not_a_repeat(self) -> None:
        from tailorbird.provider import ProviderError

        fake = _fake("only")
        fake.complete(_request())
        with self.assertRaises(ProviderError):
            fake.complete(_request())
        self.assertEqual(len(fake.requests), 2)


class Replay(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.cache = Path(holder.name) / "cache"

    def _replay(self, inner):
        from tailorbird.provider import ReplayProvider

        return ReplayProvider(inner, self.cache)

    def test_a_miss_asks_the_inner_provider_and_returns_its_response(self) -> None:
        scripted = _response("fresh")
        inner = _fake(scripted)
        self.assertEqual(self._replay(inner).complete(_request()), scripted)
        self.assertEqual(len(inner.requests), 1)

    def test_a_hit_returns_the_same_text_without_asking_again(self) -> None:
        inner = _fake(_response("fresh", stop_reason="max_tokens"), "must not be reached")
        replay = self._replay(inner)
        first, second = replay.complete(_request()), replay.complete(_request())
        self.assertEqual((second.text, second.stop_reason), (first.text, "max_tokens"))
        self.assertEqual(len(inner.requests), 1)

    def test_a_hit_is_marked_as_a_replay_and_reports_no_usage(self) -> None:
        from tailorbird.provider import Usage

        replay = self._replay(_fake(_response("fresh")))
        replay.complete(_request())
        second = replay.complete(_request())
        self.assertEqual((second.replayed, second.usage), (True, Usage(0, 0, 0)))

    def test_the_cache_outlives_the_provider_object(self) -> None:
        self._replay(_fake(_response("kept"))).complete(_request())
        untouched = _fake()
        self.assertEqual(self._replay(untouched).complete(_request()).text, "kept")
        self.assertEqual(untouched.requests, [])

    def test_a_different_request_is_a_miss(self) -> None:
        inner = _fake("one", "two")
        replay = self._replay(inner)
        replay.complete(_request(prompt="first"))
        self.assertEqual(replay.complete(_request(prompt="second")).text, "two")

    def test_a_change_of_timeout_alone_is_still_a_hit(self) -> None:
        inner = _fake("one")
        replay = self._replay(inner)
        replay.complete(_request(timeout_s=10.0))
        self.assertEqual(replay.complete(_request(timeout_s=99.0)).text, "one")

    def test_one_file_per_request_named_by_its_key_and_readable_as_json(self) -> None:
        self._replay(_fake(_response("fresh"))).complete(_request())
        files = list(self.cache.iterdir())
        self.assertEqual([f.name for f in files], [_request().key() + ".json"])
        stored = json.loads(files[0].read_text(encoding="utf-8"))
        self.assertEqual((stored["request"]["prompt"], stored["response"]["text"]),
                         ("Write a timer.", "fresh"))

    def test_a_hit_leaves_the_cache_file_byte_for_byte_alone(self) -> None:
        replay = self._replay(_fake(_response("fresh")))
        replay.complete(_request())
        file = next(self.cache.iterdir())
        before = file.read_bytes()
        replay.complete(_request())
        self.assertEqual(file.read_bytes(), before)

    def test_an_unreadable_cache_file_is_an_error_and_nothing_is_asked(self) -> None:
        from tailorbird.provider import ProviderError

        self.cache.mkdir()
        broken = self.cache / (_request().key() + ".json")
        broken.write_text("{not json", encoding="utf-8")
        inner = _fake("must not be reached")
        with self.assertRaises(ProviderError) as caught:
            self._replay(inner).complete(_request())
        self.assertIn(broken.name, str(caught.exception))
        self.assertEqual(inner.requests, [])
        self.assertEqual(broken.read_text(encoding="utf-8"), "{not json")

    def test_a_cache_file_for_another_request_is_an_error(self) -> None:
        from tailorbird.provider import ProviderError

        replay = self._replay(_fake(_response("fresh")))
        replay.complete(_request(prompt="first"))
        stored = next(self.cache.iterdir())
        stored.rename(self.cache / (_request(prompt="second").key() + ".json"))
        with self.assertRaises(ProviderError):
            replay.complete(_request(prompt="second"))

    def test_a_failed_call_stores_nothing(self) -> None:
        from tailorbird.provider import ProviderError

        with self.assertRaises(ProviderError):
            self._replay(_fake()).complete(_request())
        self.assertEqual(list(self.cache.iterdir()) if self.cache.exists() else [], [])

    def test_a_file_that_appears_during_the_call_is_kept_not_overwritten(self) -> None:
        """Two runs at once: the other one stored its answer while this one was asking."""
        from tailorbird.provider import Usage

        cache = self.cache
        cache.mkdir()
        other_run = cache / (_request().key() + ".json")

        class SlowProvider:
            def complete(self, request):
                other_run.write_text("the other run's record", encoding="utf-8")
                return _response("mine", usage=Usage(5, 5, 0))

        response = self._replay(SlowProvider()).complete(_request())
        self.assertEqual(other_run.read_text(encoding="utf-8"), "the other run's record")
        self.assertEqual((response.text, response.replayed), ("mine", False))

    def test_text_survives_the_round_trip_exactly(self) -> None:
        awkward = "line one\r\nTab\there — ünïcödé 🐦\n\n  trailing  "
        replay = self._replay(_fake(_response(awkward)))
        replay.complete(_request())
        self.assertEqual(replay.complete(_request()).text, awkward)


if __name__ == "__main__":
    unittest.main()
