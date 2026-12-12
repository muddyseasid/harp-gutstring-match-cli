"""End-to-end acceptance tests for withdrawal purity, re-partition parity, and concurrency."""

from __future__ import annotations

import copy
import random
import threading
import unittest

from harp_gutstring_match.harp_ckpt_ledger import HarpCheckpointLedger
from harp_gutstring_match.pipeline import HarpMatchPipeline
from harp_gutstring_match.string_parity_audit import (
    build_sample_catalog,
    build_sample_query,
)


def _signature(pipeline: HarpMatchPipeline) -> dict:
    state = pipeline.snapshot_state()
    return {
        "weights": copy.deepcopy(state["weights"]),
        "total": state["ranking"]["total_score_micro"],
        "count": state["ranking"]["active_count"],
        "top": tuple(
            (item["string_sku"], item["score_micro"]) for item in state["ranking"]["top_k"]
        ),
        "octaves": tuple(
            (b["octave_band"], b["item_count"], b["total_score_micro"])
            for b in state["ranking"]["octave_buckets"]
        ),
        "lots": tuple(state["quarantined_lots"]),
    }


class TestWithdrawalPurity(unittest.TestCase):
    """A withdrawn batch must leave no score, timbre-weight, risk, or ranking trace."""

    def test_withdraw_restores_exact_pre_batch_state(self) -> None:
        query = build_sample_query()
        batch_a = build_sample_catalog(8, start_seq=1)
        batch_b = build_sample_catalog(6, start_seq=101)

        baseline = HarpMatchPipeline(":memory:")
        baseline.recommend_batch("A", batch_a, query, expected_epoch=0)
        expected = _signature(baseline)
        baseline.close()

        pipe = HarpMatchPipeline(":memory:")
        pipe.recommend_batch("A", batch_a, query, expected_epoch=0)
        before = _signature(pipe)
        pipe.recommend_batch("B", batch_b, query, expected_epoch=1)
        self.assertNotEqual(_signature(pipe), before)
        out = pipe.withdraw_batch("B")
        self.assertEqual(_signature(pipe), expected)
        # Journal no longer carries the withdrawn batch.
        self.assertEqual(
            [row["batch_key"] for row in pipe._ledger.list_batch_journal()], ["A"]
        )
        self.assertIn("rerank_scope", out)
        pipe.close()

    def test_withdrawn_batch_gradient_removed_from_weights(self) -> None:
        query = build_sample_query()
        pipe = HarpMatchPipeline(":memory:")
        pipe.recommend_batch("A", build_sample_catalog(8, 1), query, expected_epoch=0)
        weights_a = copy.deepcopy(pipe.snapshot_state()["weights"])
        pipe.recommend_batch("B", build_sample_catalog(6, 101), query, expected_epoch=1)
        pipe.withdraw_batch("B")
        self.assertEqual(pipe.snapshot_state()["weights"], weights_a)
        pipe.close()


class TestRepartitionParity(unittest.TestCase):
    """Shuffled or re-partitioned re-submission of the same pool reproduces the ranking."""

    def _run(self, partitions, prefix, query) -> dict:
        pipe = HarpMatchPipeline(":memory:")
        for idx, part in enumerate(partitions):
            pipe.recommend_batch(f"{prefix}-{idx}", part, query, expected_epoch=idx)
        sig = _signature(pipe)
        pipe.close()
        return sig

    def test_shuffle_and_chunking_leave_result_invariant(self) -> None:
        query = build_sample_query()
        catalog = build_sample_catalog(18, start_seq=1)
        reference = self._run([catalog], "full", query)

        shuffled = list(catalog)
        random.Random(7).shuffle(shuffled)
        variants = {
            "shuffled_single": [shuffled],
            "two_chunks": [catalog[:7], catalog[7:]],
            "shuffled_two_chunks": [shuffled[::2], shuffled[1::2]],
            "micro_batches": [
                catalog[i : i + 3] for i in range(0, len(catalog), 3)
            ],
        }
        for name, parts in variants.items():
            with self.subTest(mode=name):
                self.assertEqual(self._run(parts, name, query), reference)

    def test_resubmission_after_withdrawal_matches_clean_ingest(self) -> None:
        query = build_sample_query()
        catalog = build_sample_catalog(12, start_seq=1)

        clean = HarpMatchPipeline(":memory:")
        clean.recommend_batch("only", catalog, query, expected_epoch=0)
        clean_sig = _signature(clean)
        clean.close()

        pipe = HarpMatchPipeline(":memory:")
        pipe.recommend_batch("first", catalog[:6], query, expected_epoch=0)
        pipe.recommend_batch("second", catalog[6:], query, expected_epoch=1)
        pipe.withdraw_batch("first")
        pipe.withdraw_batch("second")
        # Re-submit the same pool with a different ordering under new batch keys.
        reordered = list(reversed(catalog))
        pipe.recommend_batch("rebuilt", reordered, query, expected_epoch=2)
        self.assertEqual(_signature(pipe), clean_sig)
        pipe.close()


class TestNoStepIsolation(unittest.TestCase):
    """No-step batches contribute scores but never move the learned timbre weights."""

    def test_no_step_batch_keeps_weights_but_changes_ranking_scope(self) -> None:
        query = build_sample_query()
        pipe = HarpMatchPipeline(":memory:")
        first = pipe.recommend_batch(
            "A", build_sample_catalog(10, 1), query, expected_epoch=0
        )
        second = pipe.recommend_batch(
            "B", build_sample_catalog(4, 201), query, expected_epoch=1,
            apply_weight_step=False,
        )
        self.assertEqual(second["weights"], first["weights"])
        self.assertFalse(second["rerank_scope"]["full_rerank"])
        self.assertEqual(
            set(second["rerank_scope"]["rescored_octaves"]),
            set(second["rerank_scope"]["changed_octaves"]),
        )
        pipe.close()


class TestConcurrentPublishWithdraw(unittest.TestCase):
    """Concurrent publish and withdrawal never produce a mixed pre/post-withdrawal view."""

    def test_concurrent_mutations_keep_ledger_consistent(self) -> None:
        query = build_sample_query()
        for trial in range(20):
            pipe = HarpMatchPipeline(":memory:")
            pipe.recommend_batch(
                "base", build_sample_catalog(8, 1), query, expected_epoch=0
            )
            barrier = threading.Barrier(2)

            def publish() -> None:
                barrier.wait()
                try:
                    pipe.recommend_batch(
                        f"new-{trial}",
                        build_sample_catalog(5, 301),
                        query,
                        expected_epoch=1,
                    )
                except Exception:
                    pass

            def withdraw() -> None:
                barrier.wait()
                try:
                    pipe.withdraw_batch("base")
                except Exception:
                    pass

            t1 = threading.Thread(target=publish)
            t2 = threading.Thread(target=withdraw)
            t1.start(); t2.start(); t1.join(); t2.join()

            state = pipe.snapshot_state()
            bucket_sum = sum(
                b["total_score_micro"] for b in state["ranking"]["octave_buckets"]
            )
            self.assertEqual(bucket_sum, state["ranking"]["total_score_micro"])
            committed = [
                r for r in pipe._ledger.list_receipts() if r.status == "COMMITTED"
            ]
            self.assertEqual(len(committed), len(pipe._ledger.list_batch_journal()))
            pipe.close()


class TestBatchJournalLedger(unittest.TestCase):
    """The rebuild journal is maintained across commit, withdraw, and rollback."""

    def test_journal_rows_track_lifecycle(self) -> None:
        ledger = HarpCheckpointLedger(":memory:")
        try:
            ledger.commit_batch("b1", 0, "h1", 2, 100, _weights(), 1, 100, 2)
            ledger.record_batch_journal("b1", 1, "h1", True, "{}")
            ledger.commit_batch("b2", 1, "h2", 2, 200, _weights(), 2, 300, 4)
            ledger.record_batch_journal("b2", 2, "h2", False, "{}")
            rows = ledger.list_batch_journal()
            self.assertEqual([r["batch_key"] for r in rows], ["b1", "b2"])
            self.assertTrue(rows[1]["apply_weight_step"] is False)

            ledger.withdraw_batch("b2", "retract", 100, 2)
            self.assertEqual(
                [r["batch_key"] for r in ledger.list_batch_journal()], ["b1"]
            )
        finally:
            ledger.close()

    def test_rollback_purges_journal_rows_after_target(self) -> None:
        ledger = HarpCheckpointLedger(":memory:")
        try:
            ledger.commit_batch("b1", 0, "h1", 2, 100, _weights(), 1, 100, 2)
            ledger.record_batch_journal("b1", 1, "h1", True, "{}")
            ledger.commit_batch("b2", 1, "h2", 2, 200, _weights(), 2, 300, 4)
            ledger.record_batch_journal("b2", 2, "h2", True, "{}")
            ledger.rollback_to_epoch(1)
            self.assertEqual(
                [r["batch_key"] for r in ledger.list_batch_journal()], ["b1"]
            )
        finally:
            ledger.close()


def _weights() -> str:
    import json

    return json.dumps(
        {"tension": "0.42", "decay": "0.28", "humidity": "0.18", "varnish": "0.12"},
        sort_keys=True,
    )


if __name__ == "__main__":
    unittest.main()
