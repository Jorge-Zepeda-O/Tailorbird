"""Consequences: what a change to one node affects, computed from the plan's graph."""

import unittest
from pathlib import Path

import weaver
from weaver import load_plan, parse_plan

WEAVER_EXAMPLE = Path(weaver.__file__).resolve().parent.parent / "examples" / "weaver_plan.toml"


def _plan(*nodes: dict, overlap: list[dict] | None = None):
    data = {"plan": {"schema": 3, "title": "Tea timer"}, "node": list(nodes)}
    if overlap:
        data["overlap"] = overlap
    return parse_plan(data)


def _chain_plan():
    """A0 -> A1 -> A3 -> M1 -> V1 over build seams; A3 also consumes A2 at runtime."""
    return _plan(
        {"id": "A0", "title": "Clock source", "status": "done"},
        {"id": "A1", "title": "Tick counter", "deps": ["A0"]},
        {"id": "A2", "title": "Bell"},
        {"id": "A3", "title": "Countdown", "status": "doing", "deps": ["A1"], "runtime_deps": ["A2"]},
        {"id": "M1", "title": "Timer", "kind": "merge", "deps": ["A3"], "verify": "run it"},
        {"id": "V1", "title": "v0.1", "kind": "release", "deps": ["M1"], "verify": "tag it"},
    )


def _compute(plan, node_id):
    """The one place the tests call the unit under test."""
    from tailorbird.consequences import compute_consequences

    return compute_consequences(plan, node_id)


class Dependents(unittest.TestCase):
    def test_links_truth_table(self) -> None:
        """Who is affected by a change to the node, and how each one is reached."""
        table = {
            "A0": [("A1", "build"), ("A3", "indirect"), ("M1", "indirect"), ("V1", "indirect")],
            "A1": [("A3", "build"), ("M1", "indirect"), ("V1", "indirect")],
            "A2": [("A3", "runtime"), ("M1", "indirect"), ("V1", "indirect")],
            "A3": [("M1", "build"), ("V1", "indirect")],
            "M1": [("V1", "build")],
            "V1": [],
        }
        plan = _chain_plan()
        for node_id, expected in table.items():
            with self.subTest(node=node_id):
                found = [(d.id, d.link) for d in _compute(plan, node_id).dependents]
                self.assertEqual(found, expected)

    def test_a_dependent_carries_its_title_kind_and_status(self) -> None:
        first = _compute(_chain_plan(), "A1").dependents[0]
        self.assertEqual((first.id, first.title, first.kind, first.status),
                         ("A3", "Countdown", "atom", "doing"))

    def test_dependents_come_in_plan_order_whatever_the_path_length(self) -> None:
        plan = _plan(
            {"id": "A0", "title": "Root"},
            {"id": "A1", "title": "Far", "deps": ["A2"]},
            {"id": "A2", "title": "Near", "deps": ["A0"]},
        )
        self.assertEqual([d.id for d in _compute(plan, "A0").dependents], ["A1", "A2"])

    def test_a_node_reached_twice_is_listed_once_by_its_direct_link(self) -> None:
        plan = _plan(
            {"id": "A0", "title": "Root"},
            {"id": "A1", "title": "Middle", "deps": ["A0"]},
            {"id": "A2", "title": "Both", "deps": ["A0", "A1"]},
        )
        self.assertEqual([(d.id, d.link) for d in _compute(plan, "A0").dependents],
                         [("A1", "build"), ("A2", "build")])

    def test_unrelated_nodes_and_the_node_itself_are_not_dependents(self) -> None:
        ids = {d.id for d in _compute(_chain_plan(), "A2").dependents}
        self.assertEqual(ids & {"A0", "A1", "A2"}, set())


class RuntimeConsumers(unittest.TestCase):
    def test_only_direct_runtime_dependents_are_consumers(self) -> None:
        table = {"A2": ["A3"], "A1": [], "A0": [], "V1": []}
        plan = _chain_plan()
        for node_id, expected in table.items():
            with self.subTest(node=node_id):
                self.assertEqual([d.id for d in _compute(plan, node_id).runtime_consumers], expected)


class WaitingReleases(unittest.TestCase):
    def _two_releases(self, v1_status: str):
        return _plan(
            {"id": "A0", "title": "Core", "status": "done"},
            {"id": "V1", "title": "v0.1", "kind": "release", "status": v1_status,
             "deps": ["A0"], "verify": "tag"},
            {"id": "A1", "title": "Extra", "deps": ["V1"]},
            {"id": "V2", "title": "v0.2", "kind": "release", "deps": ["A1"], "verify": "tag"},
            {"id": "V9", "title": "Elsewhere", "kind": "release", "verify": "tag"},
        )

    def test_every_unfinished_release_downstream_waits(self) -> None:
        found = [r.id for r in _compute(self._two_releases("todo"), "A0").waiting_releases]
        self.assertEqual(found, ["V1", "V2"])

    def test_a_finished_release_no_longer_waits(self) -> None:
        found = [r.id for r in _compute(self._two_releases("done"), "A0").waiting_releases]
        self.assertEqual(found, ["V2"])

    def test_a_merge_is_not_a_release(self) -> None:
        self.assertEqual([r.id for r in _compute(_chain_plan(), "A3").waiting_releases], ["V1"])

    def test_a_release_does_not_wait_on_itself(self) -> None:
        self.assertEqual(_compute(_chain_plan(), "V1").waiting_releases, ())


class SharedFiles(unittest.TestCase):
    def _state(self, plan, node_id="A1"):
        return [(s.file, s.other, s.state) for s in _compute(plan, node_id).shared_files]

    def test_states_truth_table(self) -> None:
        mine = {"id": "A1", "title": "Mine", "group": "left", "files": ["f.py"]}
        cases = {
            "nothing sequences the two": (
                _plan(mine, {"id": "B1", "title": "Other", "group": "right", "files": ["f.py"]}),
                "open"),
            "the plan acknowledges it": (
                _plan(mine, {"id": "B1", "title": "Other", "group": "right", "files": ["f.py"]},
                      overlap=[{"file": "f.py", "nodes": ["A1", "B1"], "reason": "both append"}]),
                "acknowledged"),
            "same group": (
                _plan(mine, {"id": "B1", "title": "Other", "group": "left", "files": ["f.py"]}),
                "sequenced"),
            "the other depends on the node": (
                _plan(mine, {"id": "B1", "title": "Other", "group": "right", "deps": ["A1"],
                             "files": ["f.py"]}),
                "sequenced"),
            "the node depends on the other, indirectly": (
                _plan({"id": "B1", "title": "Other", "group": "right", "files": ["f.py"]},
                      {"id": "B2", "title": "Between", "group": "right", "deps": ["B1"]},
                      {**mine, "runtime_deps": ["B2"]}),
                "sequenced"),
            "both landed in a finished merge": (
                _plan({**mine, "status": "done"},
                      {"id": "B1", "title": "Other", "group": "right", "status": "done",
                       "files": ["f.py"]},
                      {"id": "M1", "title": "Join", "kind": "merge", "status": "done",
                       "deps": ["A1", "B1"], "verify": "run"}),
                "history"),
            "both landed, and neither has a group": (
                _plan({"id": "A1", "title": "Mine", "status": "done", "files": ["f.py"]},
                      {"id": "B1", "title": "Other", "status": "done", "files": ["f.py"]},
                      {"id": "M1", "title": "Join", "kind": "merge", "status": "done",
                       "deps": ["A1", "B1"], "verify": "run"}),
                "history"),
        }
        for label, (plan, expected) in cases.items():
            with self.subTest(case=label):
                self.assertEqual(self._state(plan), [("f.py", "B1", expected)])

    def test_the_acknowledged_reason_is_carried_and_others_have_none(self) -> None:
        others = [{"id": "B1", "title": "Other", "group": "right", "files": ["f.py"]},
                  {"id": "C1", "title": "Third", "group": "far", "files": ["f.py"]}]
        plan = _plan({"id": "A1", "title": "Mine", "group": "left", "files": ["f.py"]}, *others,
                     overlap=[{"file": "f.py", "nodes": ["A1", "B1"], "reason": "both append"}])
        found = [(s.other, s.other_title, s.state, s.reason)
                 for s in _compute(plan, "A1").shared_files]
        self.assertEqual(found, [("B1", "Other", "acknowledged", "both append"),
                                 ("C1", "Third", "open", "")])

    def test_only_the_nodes_own_files_count_ordered_by_file_then_plan_order(self) -> None:
        plan = _plan(
            {"id": "A1", "title": "Mine", "group": "left", "files": ["z.py", "a.py", "solo.py"]},
            {"id": "B1", "title": "Other", "group": "right", "files": ["z.py", "theirs.py"]},
            {"id": "C1", "title": "Third", "group": "far", "files": ["a.py", "theirs.py", "z.py"]},
        )
        self.assertEqual([(f, o) for f, o, _ in self._state(plan)],
                         [("a.py", "C1"), ("z.py", "B1"), ("z.py", "C1")])

    def test_a_node_with_no_files_shares_none(self) -> None:
        self.assertEqual(_compute(_chain_plan(), "A3").shared_files, ())


class KnownNames(unittest.TestCase):
    def test_names_are_the_node_its_files_and_everything_the_facts_mention(self) -> None:
        plan = _plan(
            {"id": "A1", "title": "Mine", "group": "left", "files": ["f.py", "solo.py"]},
            {"id": "B1", "title": "Other", "group": "right", "files": ["f.py", "theirs.py"]},
            {"id": "A2", "title": "Next", "group": "left", "deps": ["A1"]},
            {"id": "Z9", "title": "Unrelated"},
        )
        self.assertEqual(_compute(plan, "A1").known_names,
                         frozenset({"A1", "A2", "B1", "f.py", "solo.py"}))


class AsText(unittest.TestCase):
    def test_every_fact_appears_in_the_text(self) -> None:
        plan = _plan(
            {"id": "A1", "title": "Mine", "group": "left", "files": ["f.py"]},
            {"id": "B1", "title": "Other", "group": "right", "files": ["f.py"]},
            {"id": "A2", "title": "Reader", "group": "left", "runtime_deps": ["A1"]},
            {"id": "V1", "title": "v0.1", "kind": "release", "deps": ["A2"], "verify": "tag"},
            overlap=[{"file": "f.py", "nodes": ["A1", "B1"], "reason": "both append"}],
        )
        text = _compute(plan, "A1").as_text()
        for expected in ("CONSEQUENCES OF CHANGING A1: Mine",
                         "- A2 [runtime, atom, todo] Reader",
                         "- V1 [indirect, release, todo] v0.1",
                         "RUNTIME CONSUMERS:\n- A2 Reader",
                         "- f.py: also touched by B1 (Other), acknowledged: both append",
                         "RELEASES WAITING:\n- V1 v0.1"):
            with self.subTest(line=expected):
                self.assertIn(expected, text)

    def test_empty_sections_say_so_instead_of_vanishing(self) -> None:
        text = _compute(_plan({"id": "A1", "title": "Alone"}), "A1").as_text()
        self.assertEqual(text.count("(none)"), 4)

    def test_the_text_is_the_same_for_the_same_plan(self) -> None:
        self.assertEqual(_compute(_chain_plan(), "A0").as_text(),
                         _compute(_chain_plan(), "A0").as_text())


class Refusals(unittest.TestCase):
    def test_an_unknown_node_is_refused_naming_the_known_ones(self) -> None:
        from tailorbird.consequences import ConsequencesError

        with self.assertRaises(ConsequencesError) as caught:
            _compute(_chain_plan(), "A7")
        self.assertIn("A7", str(caught.exception))
        self.assertIn("A0, A1, A2, A3, M1, V1", str(caught.exception))


class WeaverExamplePlan(unittest.TestCase):
    def test_every_node_of_a_real_plan_yields_facts_that_name_only_the_plan(self) -> None:
        plan = load_plan(WEAVER_EXAMPLE)
        in_plan = {n.id for n in plan.nodes} | {f for n in plan.nodes for f in n.files}
        for node in plan.nodes:
            with self.subTest(node=node.id):
                facts = _compute(plan, node.id)
                self.assertLessEqual(facts.known_names, in_plan)
                self.assertIn(node.id, facts.as_text())


if __name__ == "__main__":
    unittest.main()
