"""End-to-end pipeline benchmark exercising the journal rebuild path.

Run with: PYTHONPATH=src python3 -I scratch/bench_pipeline.py
"""

from __future__ import annotations

import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harp_gutstring_match.pipeline import HarpMatchPipeline
from harp_gutstring_match.string_parity_audit import (
    build_sample_catalog,
    build_sample_query,
)


def main(items: int = 600, batches: int = 12) -> None:
    query = build_sample_query()
    per_batch = max(1, items // batches)
    tracemalloc.start()
    tracemalloc.reset_peak()
    pipe = HarpMatchPipeline(":memory:")
    latencies = []
    processed = 0
    start = time.perf_counter()
    for b in range(batches):
        size = items - processed if b == batches - 1 else per_batch
        chunk = build_sample_catalog(size, start_seq=processed + 1)
        t0 = time.perf_counter()
        pipe.recommend_batch(f"p-{b}", chunk, query, expected_epoch=b)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        processed += len(chunk)
    # Include a withdrawal (full rebuild with one fewer batch).
    t0 = time.perf_counter()
    pipe.withdraw_batch("p-0")
    latencies.append((time.perf_counter() - t0) * 1000.0)
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    latencies.sort()
    p95 = latencies[min(len(latencies) - 1, int(__import__("math").ceil(0.95 * len(latencies))) - 1)]
    print(
        {
            "items": items,
            "batches": batches,
            "elapsed_seconds": round(elapsed, 4),
            "p95_latency_ms": round(p95, 3),
            "peak_memory_kib": round(peak / 1024.0, 2),
            "throughput_per_sec": round(processed / elapsed, 1),
        }
    )
    pipe.close()


if __name__ == "__main__":
    main()
