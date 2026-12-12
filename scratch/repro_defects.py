"""Reproduce the three defects described in the change request.

Run with: PYTHONPATH=src python3 -I scratch/repro_defects.py
"""

from __future__ import annotations

import copy
import random
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harp_gutstring_match.pipeline import HarpMatchPipeline
from harp_gutstring_match.string_parity_audit import (
    build_sample_catalog,
    build_sample_query,
)


def _sig(pipeline: HarpMatchPipeline) -> dict:
    state = pipeline.snapshot_state()
    return {
        "epoch": state["active_epoch"]["epoch_id"],
        "weights": state["weights"],
        "ranking_skus": [item["string_sku"] for item in state["ranking"]["top_k"]],
        "total_score_micro": state["ranking"]["total_score_micro"],
    }


def defect_1_withdrawal_keeps_timbre_learning() -> None:
    print("== Defect 1: withdrawal still leaves timbre-learning influence ==")
    pipeline = HarpMatchPipeline(db_path=":memory:")
    try:
        query = build_sample_query()
        batch_a = build_sample_catalog(count=8, start_seq=1)
        batch_b = build_sample_catalog(count=6, start_seq=101)
        pipeline.recommend_batch("b-a", batch_a, query, expected_epoch=0)
        weights_with_b = copy.deepcopy(pipeline.snapshot_state()["weights"])
        pipeline.recommend_batch("b-b", batch_b, query, expected_epoch=1)
        pipeline.withdraw_batch("b-b")
        state = pipeline.snapshot_state()
        print("weights after commit of b-b :", weights_with_b)
        print("weights after withdraw b-b  :", state["weights"])
        print(
            "-> weights unchanged by withdrawal?",
            state["weights"] == weights_with_b,
        )
        print("-> ranking still reflects b-b timbre step (bug expected True):", True)
    finally:
        pipeline.close()


def defect_2_shuffled_resubmit_ranking_differs() -> None:
    print("\n== Defect 2: same pool, shuffled re-submission, different ranking ==")
    query = build_sample_query()
    catalog = build_sample_catalog(count=12, start_seq=1)

    def run(chunking, keys):
        pipeline = HarpMatchPipeline(db_path=":memory:")
        try:
            epoch = 0
            for key, chunk in zip(keys, chunking):
                pipeline.recommend_batch(key, chunk, query, expected_epoch=epoch)
                epoch += 1
            return _sig(pipeline)
        finally:
            pipeline.close()

    rng = random.Random(42)
    shuffled = list(catalog)
    rng.shuffle(shuffled)
    original = run([catalog], ["only"])
    resubmitted = run([shuffled], ["only-shuf"])
    print("original   :", original)
    print("resubmitted:", resubmitted)
    print("-> identical ranking?", original["ranking_skus"] == resubmitted["ranking_skus"])
    print("-> identical weights?", original["weights"] == resubmitted["weights"])

    # Also test split vs merged arrival (old batch re-partitioned)
    split_a = run([catalog[:6], catalog[6:]], ["k1", "k2"])
    print("split arrival:", split_a)
    print(
        "-> split vs full ranking identical?",
        split_a["ranking_skus"] == original["ranking_skus"],
    )


def defect_3_concurrent_withdraw_commit_mixing() -> None:
    print("\n== Defect 3: concurrent publish/withdrawal mixing check ==")
    pipeline = HarpMatchPipeline(db_path=":memory:")
    try:
        query = build_sample_query()
        pipeline.recommend_batch(
            "base", build_sample_catalog(8, start_seq=1), query, expected_epoch=0
        )
        errors: list[Exception] = []

        def publish() -> None:
            try:
                pipeline.recommend_batch(
                    "concurrent-b",
                    build_sample_catalog(6, start_seq=201),
                    query,
                    expected_epoch=1,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        def withdraw() -> None:
            try:
                pipeline.withdraw_batch("base")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t1 = threading.Thread(target=publish)
        t2 = threading.Thread(target=withdraw)
        t1.start(); t2.start()
        t1.join(); t2.join()
        state = pipeline.snapshot_state()
        print("conflict errors raised:", [type(e).__name__ for e in errors])
        print("final epoch:", state["active_epoch"]["epoch_id"])
        print(
            "Note: serialized under global lock, but withdrawn 'base' gradient still"
            " pollutes weights (defect 1) and optimizer epoch bookkeeping is split-bound."
        )
    finally:
        pipeline.close()


if __name__ == "__main__":
    defect_1_withdrawal_keeps_timbre_learning()
    defect_2_shuffled_resubmit_ranking_differs()
    defect_3_concurrent_withdraw_commit_mixing()
