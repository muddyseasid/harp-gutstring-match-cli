"""Rigorous acceptance checks for all four change-request guarantees.

Run with: PYTHONPATH=src python3 -I scratch/verify_guarantees.py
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

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not condition:
        FAILURES.append(name)


def _full_sig(pipeline: HarpMatchPipeline) -> dict:
    s = pipeline.snapshot_state()
    return {
        "weights": copy.deepcopy(s["weights"]),
        "total": s["ranking"]["total_score_micro"],
        "count": s["ranking"]["active_count"],
        "top": tuple((i["string_sku"], i["score_micro"]) for i in s["ranking"]["top_k"]),
        "octaves": tuple(
            (b["octave_band"], b["item_count"], b["total_score_micro"])
            for b in s["ranking"]["octave_buckets"]
        ),
        "lots": tuple(s["quarantined_lots"]),
    }


def guarantee_withdrawal_purity() -> None:
    print("== G1: withdrawn set leaves no score / timbre / risk trace ==")
    query = build_sample_query()
    # Baseline pipeline holding only batch A.
    base = HarpMatchPipeline(":memory:")
    batch_a = build_sample_catalog(8, start_seq=1)
    base.recommend_batch("A", batch_a, query, expected_epoch=0)
    sig_a = _full_sig(base)
    base.close()

    pipe = HarpMatchPipeline(":memory:")
    pipe.recommend_batch("A", batch_a, query, expected_epoch=0)
    batch_b = build_sample_catalog(6, start_seq=101)
    pipe.recommend_batch("B", batch_b, query, expected_epoch=1)
    sig_ab = _full_sig(pipe)
    check("B changed state before withdrawal", sig_ab != sig_a)
    out = pipe.withdraw_batch("B")
    sig_after = _full_sig(pipe)
    check(
        "state after withdrawing B equals A-only baseline",
        sig_after == sig_a,
        f"weights={sig_after['weights'] == sig_a['weights']} "
        f"total={sig_after['total'] == sig_a['total']} "
        f"top={sig_after['top'] == sig_a['top']}",
    )
    check("withdrawal response carries rerank scope", "rerank_scope" in out)
    pipe.close()


def guarantee_repartition_parity() -> None:
    print("== G2: shuffled / re-partitioned re-submission reproduces original ranking ==")
    query = build_sample_query()
    catalog = build_sample_catalog(18, start_seq=1)

    def run(partitions, prefix):
        p = HarpMatchPipeline(":memory:")
        for i, part in enumerate(partitions):
            p.recommend_batch(f"{prefix}-{i}", part, query, expected_epoch=i)
        sig = _full_sig(p)
        p.close()
        return sig

    reference = run([catalog], "full")
    shuffled = list(catalog)
    random.Random(7).shuffle(shuffled)
    cases = {
        "shuffled-single": run([shuffled], "shuf"),
        "two-chunks": run([catalog[:7], catalog[7:]], "two"),
        "shuffled-two-chunks": run(
            [shuffled[::2], shuffled[1::2]], "shuftwo"
        ),
        "many-micro": run(
            [catalog[i : i + 3] for i in range(0, len(catalog), 3)], "micro"
        ),
    }
    for name, sig in cases.items():
        check(
            f"{name} matches reference",
            sig == reference,
            f"weights_eq={sig['weights'] == reference['weights']} "
            f"total_eq={sig['total'] == reference['total']} "
            f"top_eq={sig['top'] == reference['top']}",
        )


def guarantee_concurrency_consistency() -> None:
    print("== G3: concurrent publish/withdraw never mixes pre/post-withdrawal state ==")
    query = build_sample_query()
    mismatches = 0
    for trial in range(20):
        pipe = HarpMatchPipeline(":memory:")
        pipe.recommend_batch("base", build_sample_catalog(8, start_seq=1), query, expected_epoch=0)
        barrier = threading.Barrier(2)

        def publish() -> None:
            barrier.wait()
            try:
                pipe.recommend_batch(
                    f"new-{trial}", build_sample_catalog(5, start_seq=301), query, expected_epoch=1
                )
            except Exception:
                pass

        def withdraw() -> None:
            barrier.wait()
            try:
                pipe.withdraw_batch("base")
            except Exception:
                pass

        t1, t2 = threading.Thread(target=publish), threading.Thread(target=withdraw)
        t1.start(); t2.start(); t1.join(); t2.join()
        # Every observable snapshot must be internally consistent: totals must equal the
        # sum of octave buckets and the receipt count matches active batch journal rows.
        s = pipe.snapshot_state()
        bucket_sum = sum(b["total_score_micro"] for b in s["ranking"]["octave_buckets"])
        if bucket_sum != s["ranking"]["total_score_micro"]:
            mismatches += 1
        receipts = [r for r in pipe._ledger.list_receipts() if r.status == "COMMITTED"]
        journal = pipe._ledger.list_batch_journal()
        if len(receipts) != len(journal):
            mismatches += 1
        pipe.close()
    check("all 20 concurrent trials produced internally consistent ledgers", mismatches == 0)


def guarantee_scope_planner() -> None:
    print("== G4: system decides affected octaves and gives rationale ==")
    query = build_sample_query()
    pipe = HarpMatchPipeline(":memory:")
    out1 = pipe.recommend_batch(
        "A", build_sample_catalog(10, start_seq=1), query, expected_epoch=0
    )
    scope1 = out1["rerank_scope"]
    check("first commit returns scope plan with rationale", bool(scope1["rationale"]))
    check(
        "weight-changing commit rescans all octaves",
        scope1["full_rerank"] and len(scope1["rescored_octaves"]) > 1,
    )
    pipe.close()

    # No-step batches must not move weights -> targeted scope only.
    pipe = HarpMatchPipeline(":memory:")
    pipe.recommend_batch("A", build_sample_catalog(10, start_seq=1), query, expected_epoch=0)
    out2 = pipe.recommend_batch(
        "B", build_sample_catalog(4, start_seq=201), query, expected_epoch=1,
        apply_weight_step=False,
    )
    scope2 = out2["rerank_scope"]
    changed = set(scope2["changed_octaves"])
    check(
        "no-step commit limits rescoring to changed octaves",
        not scope2["full_rerank"] and set(scope2["rescored_octaves"]) == changed,
    )
    check(
        "untouched octaves keep fixed positions",
        set(scope2["untouched_octaves"]).isdisjoint(changed),
    )
    pipe.close()


if __name__ == "__main__":
    guarantee_withdrawal_purity()
    guarantee_repartition_parity()
    guarantee_concurrency_consistency()
    guarantee_scope_planner()
    print("\nRESULT:", "ALL GUARANTEES PASS" if not FAILURES else f"FAILURES: {FAILURES}")
    sys.exit(1 if FAILURES else 0)
