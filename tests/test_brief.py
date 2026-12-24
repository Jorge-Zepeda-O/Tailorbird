"""The node brief: one node's spec, gathered from a Weaver plan without a model."""

import unittest
from pathlib import Path

import weaver
from weaver import load_plan, parse_plan

WEAVER_EXAMPLE = Path(weaver.__file__).resolve().parent.parent / "examples" / "weaver_plan.toml"


def _plan(*nodes: dict, **header: str):
    return parse_plan({"plan": {"schema": 3, "title": "Tea timer", **header}, "node": list(nodes)})


def _small_plan():
    return _plan(
        {"id": "A0", "title": "Clock source", "status": "done", "files": ["timer/clock.py"]},
        {"id": "A1", "title": "Tick counter", "deps": ["A0"], "files": ["timer/count.py"]},
        {"id": "A2", "title": "Bell", "files": ["timer/bell.py"]},
        {
            "id": "A3",
            "title": "Countdown",
            "deps": ["A1"],
            "runtime_deps": ["A2"],
            "files": ["timer/countdown.py", "tests/test_countdown.py"],
            "verify": "python -m unittest tests.test_countdown",
            "decisions": ["D-4"],
            "notes": "\nCount down from a number of seconds.\nRing the bell once at zero.\n",
        },
        {"id": "M1", "title": "Timer", "kind": "merge", "deps": ["A3"]},
        {"id": "V1", "title": "v0.1", "kind": "release", "deps": ["M1"]},
        goal="Steep tea for the right time.",
    )


def _build(plan, node_id):
    """The one place the tests call the unit under test."""
    from tailorbird.brief import build_brief

    return build_brief(plan, node_id)


class NodeFields(unittest.TestCase):
    def setUp(self) -> None:
        self.brief = _build(_small_plan(), "A3")

    def test_identity_fields_come_from_the_node(self) -> None:
        self.assertEqual((self.brief.id, self.brief.title, self.brief.kind),
                         ("A3", "Countdown", "atom"))

    def test_plan_context_comes_from_the_plan(self) -> None:
        self.assertEqual((self.brief.plan_title, self.brief.plan_goal),
                         ("Tea timer", "Steep tea for the right time."))

    def test_notes_are_stripped_of_surrounding_blank_lines(self) -> None:
        self.assertEqual(self.brief.notes,
                         "Count down from a number of seconds.\nRing the bell once at zero.")

    def test_files_verify_and_decisions_are_carried_over(self) -> None:
        self.assertEqual(self.brief.files, ("timer/countdown.py", "tests/test_countdown.py"))
        self.assertEqual(self.brief.verify, "python -m unittest tests.test_countdown")
        self.assertEqual(self.brief.decisions, ("D-4",))

    def test_brief_is_immutable(self) -> None:
        with self.assertRaises(AttributeError):
            self.brief.title = "changed"


class Upstream(unittest.TestCase):
    def setUp(self) -> None:
        self.upstream = _build(_small_plan(), "A3").upstream

    def test_direct_dependencies_only_never_transitive(self) -> None:
        self.assertEqual([u.id for u in self.upstream], ["A1", "A2"])

    def test_each_dependency_keeps_its_seam(self) -> None:
        self.assertEqual({u.id: u.seam for u in self.upstream}, {"A1": "build", "A2": "runtime"})

    def test_each_dependency_carries_title_status_and_files(self) -> None:
        first = self.upstream[0]
        self.assertEqual((first.title, first.status, first.files),
                         ("Tick counter", "todo", ("timer/count.py",)))

    def test_a_root_node_has_no_upstream(self) -> None:
        self.assertEqual(_build(_small_plan(), "A0").upstream, ())


class Refusals(unittest.TestCase):
    def test_an_unknown_node_is_refused_by_name(self) -> None:
        from tailorbird.brief import BriefError

        with self.assertRaises(BriefError) as caught:
            _build(_small_plan(), "A9")
        self.assertIn("A9", str(caught.exception))

    def test_a_release_node_is_refused(self) -> None:
        from tailorbird.brief import BriefError

        with self.assertRaises(BriefError) as caught:
            _build(_small_plan(), "V1")
        self.assertIn("release", str(caught.exception))

    def test_a_merge_node_is_allowed(self) -> None:
        self.assertEqual(_build(_small_plan(), "M1").kind, "merge")


class OnHold(unittest.TestCase):
    """A32: nothing is drafted while the node, or anything it builds on, is `blocked` in the plan."""

    def _with_blocked(self, *blocked: str):
        links = {"A1": {"deps": ["A0"]}, "A2": {"runtime_deps": ["A1"]}, "A3": {"deps": ["A2"]}}
        return _plan(*({"id": n, "title": f"Part {n}", "status": "blocked" if n in blocked else "todo",
                        **links.get(n, {})} for n in ("A0", "A1", "A2", "A3", "B1")))

    def test_the_node_or_anything_upstream_holds_it_over_either_seam(self) -> None:
        from tailorbird.brief import BriefError

        # (node, blocked): itself, direct over each seam, and further up through both.
        for node, blocked in (("A1", "A1"), ("A1", "A0"), ("A2", "A1"), ("A3", "A2"), ("A3", "A1"), ("A3", "A0")):
            with self.subTest(node=node, blocked=blocked), self.assertRaises(BriefError) as caught:
                _build(self._with_blocked(blocked), node)
            self.assertIn(f"{blocked} (Part {blocked})", str(caught.exception))

    def test_every_blocked_node_is_named(self) -> None:
        from tailorbird.brief import BriefError

        with self.assertRaises(BriefError) as caught:
            _build(self._with_blocked("A0", "A2", "B1"), "A3")
        self.assertIn("A0 (Part A0), A2 (Part A2)", str(caught.exception))
        self.assertNotIn("B1", str(caught.exception))

    def test_a_blocked_node_elsewhere_or_downstream_changes_nothing(self) -> None:
        for blocked in ("B1", "A2", "A3"):
            with self.subTest(blocked=blocked):
                self.assertEqual(_build(self._with_blocked(blocked), "A1"), _build(self._with_blocked(), "A1"))


class Gaps(unittest.TestCase):
    """What a later stage would miss, reported but never guessed at."""

    def test_gaps_truth_table(self) -> None:
        full = {"notes": "Do it.", "verify": "run it", "files": ["a.py"]}
        cases = [
            ((), ()),
            (("notes",), ("no notes",)),
            (("verify",), ("no verify",)),
            (("files",), ("no files",)),
            (("notes", "verify", "files"), ("no notes", "no verify", "no files")),
        ]
        for missing, expected in cases:
            with self.subTest(missing=missing):
                node = {"id": "A0", "title": "T", **{k: v for k, v in full.items() if k not in missing}}
                self.assertEqual(_build(_plan(node), "A0").gaps, expected)

    def test_whitespace_only_notes_count_as_missing(self) -> None:
        node = {"id": "A0", "title": "T", "notes": "  \n ", "verify": "v", "files": ["a.py"]}
        self.assertEqual(_build(_plan(node), "A0").gaps, ("no notes",))


class AsText(unittest.TestCase):
    def test_golden_text_of_a_full_node(self) -> None:
        expected = (
            "PLAN: Tea timer\n"
            "GOAL: Steep tea for the right time.\n"
            "\n"
            "NODE A3 (atom): Countdown\n"
            "\n"
            "SPEC:\n"
            "Count down from a number of seconds.\n"
            "Ring the bell once at zero.\n"
            "\n"
            "FILES TO WRITE:\n"
            "- timer/countdown.py\n"
            "- tests/test_countdown.py\n"
            "\n"
            "VERIFY: python -m unittest tests.test_countdown\n"
            "\n"
            "BUILDS ON:\n"
            "- A1 [build, todo] Tick counter (files: timer/count.py)\n"
            "- A2 [runtime, todo] Bell (files: timer/bell.py)\n"
        )
        self.assertEqual(_build(_small_plan(), "A3").as_text(), expected)

    def test_golden_text_of_a_bare_node(self) -> None:
        expected = (
            "PLAN: Bare\n"
            "\n"
            "NODE A0 (atom): T\n"
            "\n"
            "SPEC:\n"
            "(none given)\n"
            "\n"
            "FILES TO WRITE:\n"
            "(none declared)\n"
            "\n"
            "VERIFY: (none given)\n"
            "\n"
            "BUILDS ON:\n"
            "(nothing)\n"
        )
        plan = parse_plan({"plan": {"schema": 3, "title": "Bare"}, "node": [{"id": "A0", "title": "T"}]})
        self.assertEqual(_build(plan, "A0").as_text(), expected)

    def test_decision_handles_stay_out_of_the_text(self) -> None:
        self.assertNotIn("D-4", _build(_small_plan(), "A3").as_text())

    def test_an_upstream_without_files_says_so(self) -> None:
        plan = _plan({"id": "A0", "title": "Bare"}, {"id": "A1", "title": "Next", "deps": ["A0"]})
        self.assertIn("- A0 [build, todo] Bare (files: none declared)\n",
                      _build(plan, "A1").as_text())


class RealPlan(unittest.TestCase):
    @unittest.skipUnless(WEAVER_EXAMPLE.exists(), "Weaver's example plan is not present")
    def test_every_buildable_node_of_weavers_example_gets_a_brief(self) -> None:
        plan = load_plan(WEAVER_EXAMPLE)
        buildable = [n for n in plan.nodes if n.kind != "release"]
        self.assertTrue(buildable)
        for node in buildable:
            with self.subTest(node=node.id):
                brief = _build(plan, node.id)
                self.assertTrue(brief.as_text().startswith(f"PLAN: {plan.title}\n"))
                self.assertEqual(len(brief.upstream), len(node.deps))


if __name__ == "__main__":
    unittest.main()
