"""Unit tests for data-driven octave re-ranking scope planning."""

from __future__ import annotations

import unittest

from harp_gutstring_match.rerank_scope_plan import RerankScopePlanner


class TestRerankScopePlanner(unittest.TestCase):
    """Verify full-vs-targeted re-rank decisions and their audit rationale."""

    def setUp(self) -> None:
        self.planner = RerankScopePlanner()
        self.octaves = (1, 2, 3, 4)
        self.counts = {1: 4, 2: 5, 3: 6, 4: 3}

    def test_weight_change_forces_full_harp_rerank(self) -> None:
        plan = self.planner.plan_scope(
            all_active_octaves=self.octaves,
            item_count_by_octave=self.counts,
            changed_octaves=(2,),
            weight_changed=True,
        )
        self.assertTrue(plan.full_rerank)
        self.assertEqual(plan.rescored_octaves, self.octaves)
        self.assertEqual(plan.untouched_octaves, ())
        self.assertTrue(plan.rationale)
        # Every octave's evidence cites the global weight reason.
        for evidence in plan.evidence:
            self.assertIn("global_timbre_weights_changed", evidence.reasons)
            self.assertTrue(evidence.affected)

    def test_unchanged_weights_limits_rescore_to_changed_octaves(self) -> None:
        plan = self.planner.plan_scope(
            all_active_octaves=self.octaves,
            item_count_by_octave=self.counts,
            changed_octaves=(3,),
            weight_changed=False,
        )
        self.assertFalse(plan.full_rerank)
        self.assertEqual(plan.rescored_octaves, (3,))
        self.assertEqual(plan.untouched_octaves, (1, 2, 4))
        affected = {e.octave_band: e for e in plan.evidence if e.affected}
        self.assertEqual(set(affected.keys()), {3})
        self.assertIn("candidate_set_changed", affected[3].reasons)

    def test_profile_change_without_weight_change_stays_targeted(self) -> None:
        plan = self.planner.plan_scope(
            all_active_octaves=self.octaves,
            item_count_by_octave=self.counts,
            changed_octaves=(1,),
            weight_changed=False,
            profile_changed_octaves=(1,),
        )
        self.assertFalse(plan.full_rerank)
        self.assertEqual(plan.rescored_octaves, (1,))

    def test_plan_is_order_invariant(self) -> None:
        kwargs = dict(
            all_active_octaves=self.octaves,
            item_count_by_octave=self.counts,
            changed_octaves=(4, 2),
            weight_changed=False,
        )
        first = self.planner.plan_scope(**kwargs)
        second = self.planner.plan_scope(**{**kwargs, "changed_octaves": (2, 4)})
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.rescored_octaves, (2, 4))

    def test_empty_pool_does_not_rerank(self) -> None:
        plan = self.planner.plan_scope(
            all_active_octaves=(),
            item_count_by_octave={},
            changed_octaves=(),
            weight_changed=True,
        )
        self.assertEqual(plan.rescored_octaves, ())
        self.assertEqual(plan.evidence, ())


if __name__ == "__main__":
    unittest.main()
