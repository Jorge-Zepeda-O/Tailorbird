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

    def test_no_third_party_dependencies_yet(self) -> None:
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        self.assertEqual(project.get("dependencies", []), [])


if __name__ == "__main__":
    unittest.main()
