"""The skeleton holds together: one version, an importable package, Weaver on the path."""

import importlib
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class Skeleton(unittest.TestCase):
    def test_package_version_matches_pyproject(self) -> None:
        import tailorbird

        declared = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
        self.assertEqual(tailorbird.__version__, declared)

    def test_weaver_loader_is_importable(self) -> None:
        # Tailorbird reads plans only through Weaver's loader. If this fails, Weaver is
        # not on this interpreter's path (see the README, "Setting up").
        try:
            loader = importlib.import_module("weaver.load")
        except ModuleNotFoundError as error:
            self.fail(f"Weaver is not importable: {error}")
        self.assertTrue(callable(getattr(loader, "load_plan", None)))

    def test_the_only_third_party_dependencies_are_approved_and_pinned_exactly(self) -> None:
        # A new dependency is a decision, not a side effect: this list changes on purpose.
        # The SDK was approved by the maintainer on 20261213.
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        self.assertEqual(project.get("dependencies", []), ["anthropic==2.20.0", "langgraph==1.2.25"])

    def test_the_constraints_file_pins_every_installed_package_exactly(self) -> None:
        lines = (ROOT / "constraints.txt").read_text().split()
        self.assertIn("langgraph==1.2.25", lines)
        for line in lines:
            with self.subTest(line=line):
                self.assertRegex(line, r"^[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+$")


if __name__ == "__main__":
    unittest.main()
