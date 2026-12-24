"""The config file: prices, the monthly limit, the timeout ceiling and each stage's bounds.

Every value is stated in the file; nothing has a default. A file that leaves one
out, names one it does not know, or sets bounds the cap would refuse is refused
when it is loaded, before any model could be asked.
"""

import os
import tempfile
import tomllib
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent

GOOD = """
monthly_limit_usd = "1.00"
max_timeout_s = 120

[coder]
model = "made-up-model"
max_tokens = 4000
thinking_budget = 1000
timeout_s = 90

[summary]
model = "made-up-model"
max_tokens = 800
thinking_budget = 0
timeout_s = 60

[prices.made-up-model]
input_usd_per_mtok = "0.10"
output_usd_per_mtok = "0.50"
max_input_tokens = 100000
as_of = "20261103"
source = "a made-up price list"
"""


def _load(text: str):
    from tailorbird.config import load_config

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "config.toml"
        path.write_text(text, encoding="utf-8")
        return load_config(path)


def _error():
    from tailorbird.config import ConfigError

    return ConfigError


class Loads(unittest.TestCase):
    def setUp(self) -> None:
        self.config = _load(GOOD)

    # -- money is exact: decimals, never floats -- #
    def test_limit_and_prices_are_exact_decimals(self) -> None:
        price = self.config.cap.prices["made-up-model"]
        self.assertEqual((self.config.cap.monthly_limit_usd, price.input_usd_per_mtok, price.output_usd_per_mtok),
                         (Decimal("1.00"), Decimal("0.10"), Decimal("0.50")))

    # -- a price keeps its date and source -- #
    def test_price_keeps_its_provenance(self) -> None:
        price = self.config.cap.prices["made-up-model"]
        self.assertEqual((price.max_input_tokens, price.as_of, price.source),
                         (100000, "20261103", "a made-up price list"))

    # -- the timeout ceiling reaches the cap -- #
    def test_timeout_ceiling(self) -> None:
        self.assertEqual(self.config.cap.max_timeout_s, 120.0)

    # -- each stage gets its own bounds -- #
    def test_stage_settings(self) -> None:
        coder, synth = self.config.coder, self.config.synth
        self.assertEqual((coder.model, coder.max_tokens, coder.thinking_budget, coder.timeout_s),
                         ("made-up-model", 4000, 1000, 90.0))
        self.assertEqual((synth.model, synth.max_tokens, synth.thinking_budget, synth.timeout_s),
                         ("made-up-model", 800, 0, 60.0))

    # -- a number written as a TOML float is still read exactly -- #
    def test_float_price_is_read_by_its_text(self) -> None:
        config = _load(GOOD.replace('input_usd_per_mtok = "0.10"', "input_usd_per_mtok = 0.1"))
        self.assertEqual(config.cap.prices["made-up-model"].input_usd_per_mtok, Decimal("0.1"))


class BoundaryPatterns(unittest.TestCase):
    """A13: the optional `boundary_patterns` key names the machine's own pattern files; A15: so does
    `allowed_handles`, for its allowed-handle lists, read the same way.

    One path or a list of them. `~` is the home folder; a relative path is read from the config
    file's folder, never from wherever the run was started. Whether the files exist is checked when
    they are loaded, not here.
    """

    KEY = "boundary_patterns"

    def _paths(self, config):
        return getattr(config, self.KEY)

    def _with(self, line: str | None):
        from tailorbird.config import load_config

        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        folder = Path(holder.name)
        text = GOOD if line is None else GOOD.replace("max_timeout_s = 120\n", f"max_timeout_s = 120\n{line}\n")
        path = folder / "config.toml"
        path.write_text(text, encoding="utf-8")
        return load_config(path), folder

    # -- absent: none named (the run line may still name some) -- #
    def test_absent(self) -> None:
        config, _ = self._with(None)
        self.assertEqual(self._paths(config), ())

    # -- one relative path: read from the config file's folder -- #
    def test_relative_to_the_config(self) -> None:
        config, folder = self._with(f'{self.KEY} ="lists/private.txt"')
        self.assertEqual(self._paths(config), (folder / "lists" / "private.txt",))

    # -- a list keeps its order; an absolute path is kept as it is -- #
    def test_list(self) -> None:
        config, folder = self._with(f'{self.KEY} =["a.txt", "/elsewhere/b.txt"]')
        self.assertEqual(self._paths(config), (folder / "a.txt", Path("/elsewhere/b.txt")))

    # -- `~` is the home folder -- #
    def test_home(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            with mock.patch.dict(os.environ, {"HOME": home}):
                config, _ = self._with(f'{self.KEY} ="~/p.txt"')
        self.assertEqual(self._paths(config), (Path(home) / "p.txt",))

    # -- a value that names nothing usable is refused, naming the key -- #
    def test_refusals(self) -> None:
        for value in ('3', '""', '[]', '["a.txt", 4]', '["a.txt", ""]'):
            with self.subTest(value=value):
                with self.assertRaises(_error()) as caught:
                    self._with(f"{self.KEY} = {value}")
                self.assertIn(self.KEY, str(caught.exception))


class AllowedHandles(BoundaryPatterns):
    KEY = "allowed_handles"


class Refuses(unittest.TestCase):
    CASES = {
        "no timeout ceiling": (GOOD.replace("max_timeout_s = 120\n", ""), "max_timeout_s"),
        "no monthly limit": (GOOD.replace('monthly_limit_usd = "1.00"\n', ""), "monthly_limit_usd"),
        "a stage left out": (GOOD.replace("[summary]", "[ignored]"), "summary"),
        "a stage bound left out": (GOOD.replace("thinking_budget = 1000\n", ""), "thinking_budget"),
        "an unknown key": (GOOD.replace("max_timeout_s = 120", "max_timeout_s = 120\nretries = 3"), "retries"),
        "an unknown stage key": (GOOD.replace("timeout_s = 90", "timeout_s = 90\ntemperature = 1"), "temperature"),
        "a limit of zero": (GOOD.replace('"1.00"', '"0"'), "monthly_limit_usd"),
        "a limit that is not a number": (GOOD.replace('"1.00"', '"one euro"'), "monthly_limit_usd"),
        "a stage timeout above the ceiling": (GOOD.replace("timeout_s = 90", "timeout_s = 121"), "ceiling"),
        "a stage model with no price": (GOOD.replace('model = "made-up-model"\nmax_tokens = 800',
                                                     'model = "other-model"\nmax_tokens = 800'), "other-model"),
        "a price with no source": (GOOD.replace('source = "a made-up price list"', 'source = ""'), "source"),
        "a negative price": (GOOD.replace('"0.50"', '"-0.50"'), "price"),
        "a bound of the wrong type": (GOOD.replace("max_tokens = 4000", 'max_tokens = "4000"'), "max_tokens"),
        "a true/false for a number": (GOOD.replace("max_tokens = 4000", "max_tokens = true"), "max_tokens"),
        "not TOML": ("monthly_limit_usd = ", "TOML"),
    }

    # -- every broken file is refused, naming what is wrong -- #
    def test_refusals(self) -> None:
        for name, (text, named) in self.CASES.items():
            with self.subTest(name):
                with self.assertRaises(_error()) as caught:
                    _load(text)
                self.assertIn(named, str(caught.exception))

    # -- a missing file is refused, not read as empty -- #
    def test_missing_file(self) -> None:
        from tailorbird.config import load_config

        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(_error()) as caught:
                load_config(Path(folder) / "absent.toml")
        self.assertIn("absent.toml", str(caught.exception))

    # -- every problem is listed at once, not only the first -- #
    def test_all_problems_listed(self) -> None:
        text = GOOD.replace("max_timeout_s = 120\n", "").replace('"1.00"', '"0"')
        with self.assertRaises(_error()) as caught:
            _load(text)
        self.assertIn("max_timeout_s", str(caught.exception))
        self.assertIn("monthly_limit_usd", str(caught.exception))


class Example(unittest.TestCase):
    """The example file in the repository states what was decided, and nothing else."""

    def setUp(self) -> None:
        self.path = ROOT / "config.example.toml"
        self.data = tomllib.loads(self.path.read_text(encoding="utf-8"))

    # -- the decided values match the docs: the limit and the dated price -- #
    def test_decided_values(self) -> None:
        price = self.data["prices"]["claude-haiku-5-5"]
        self.assertEqual(self.data["monthly_limit_usd"], "1.00")
        self.assertEqual((price["input_usd_per_mtok"], price["output_usd_per_mtok"],
                          price["max_input_tokens"], price["as_of"]), ("0.10", "0.50", 100000, "20261213"))

    # -- the approved bounds load as shipped, exactly as approved -- #
    def test_loads_with_the_approved_bounds(self) -> None:
        from tailorbird.config import load_config

        config = load_config(self.path)
        self.assertEqual(config.cap.max_timeout_s, 120)
        for stage, expected in ((config.coder, (16000, 0, 120)), (config.synth, (2000, 0, 60))):
            self.assertEqual(stage.model, "claude-haiku-5-5")
            self.assertEqual((stage.max_tokens, stage.thinking_budget, stage.timeout_s), expected)


if __name__ == "__main__":
    unittest.main()
