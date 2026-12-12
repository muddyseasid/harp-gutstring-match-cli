# Functional and Verification Specification

## Input Data Contract

Each gut-string candidate record (`GutStringRecord`) provides:

- `req_seq`: Non-negative canonical request sequence integer.
- `string_sku`: Unique catalog identifier (e.g., `GUT-O3-A4-0101`).
- `octave_band`: Integer octave register (`1` through `7`).
- `gauge_mm`: String diameter in millimeters (finite positive number).
- `working_tension_kg`: Target or measured string tension in kilograms (finite number; may contain sensor offset).
- `harmonic_decay_ms`: Acoustic sustain decay measure in milliseconds (finite number).
- `hall_humidity_pct`: Concert hall relative humidity percentage (`10.0` to `98.0`).
- `varnish_code`: Surface finish (`raw`, `light_oil`, `double_lacquer`).
- `lot_id`: Gut manufacturing batch identifier.
- `recorded_ts`: Bench test or inventory timestamp used for causal cutoff filtering.
- `relevance_label`: Pairing feedback target in `[0.0, 1.0]`.
- `active_flag` and `is_padding`: Boolean mask fields excluding discontinued or padded slots from computation.

## Behavioral Guarantees

1. **Causal Inventory Cutoff**: Any candidate with `recorded_ts > query.cutoff_ts` is excluded prior to normalization and scoring.
2. **Mask and Sentinel Isolation**: Records with `is_padding=True`, `active_flag=False`, or non-finite numeric fields (`NaN`, `inf`, `-inf`) never enter denominators, sums, Top-K rankings, or gradient accumulators.
3. **Zero-Variance and Empty-Octave Safety**: Octaves with zero samples or identical measurements yield finite zero-deviation outputs without division-by-zero failures.
4. **Six-Mode Ranking Parity**: Running `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded` modes on the same dataset produces identical integer micro-score totals, identical Top-K SKU ordering (with canonical tie-breaking on `(octave_band, string_sku, req_seq)`), and identical post-step ranking weights.
5. **Brittle-Lot Quarantine**: Manufacturing lots whose humidity-adjusted tension stress exceeds policy bounds or outlier z-thresholds are quarantined and excluded from active recommendations.
6. **Transactional Persistence**:
   - SQLite operates in WAL mode (`PRAGMA journal_mode=WAL`) with `BEGIN IMMEDIATE` write locks.
   - Replaying the same `(batch_key, payload_hash)` returns an idempotent receipt without re-accumulating scores or gradients.
   - Reusing an existing `batch_key` with a different `payload_hash` raises a payload conflict error.
   - Submitting a stale `expected_epoch` raises an epoch conflict error.
   - Late batch withdrawal cleanly removes the exact integer score contribution of that batch.
   - Version rollback restores weights, epoch counter, and clears downstream staged buffers and drift state.
7. **Withdrawal Purity**: A withdrawn batch leaves no trace anywhere in derived state. Withdrawal removes its reducer micro-scores, its exact micro-gradient contribution to the learned timbre weights, its normalization-profile influence, and its snap-risk drift/quarantine effects; the surviving state is byte-identical to a run that never ingested the batch.
8. **Re-partition and Permutation Invariance**: Re-submitting the same candidate pool as one batch, several shuffled chunks, micro-batches, or shards yields identical integer micro-score totals, identical Top-K ordering, and identical learned weights. Global octave normalization profiles are fit over the whole active pool and timbre gradients are pooled as exact integer micro-units before a single listwise weight step, so the result is a function of the committed candidate set rather than the arrival partition. Batches submitted with `apply_weight_step=false` contribute scores but never move the timbre model.
9. **Atomic Publication Fencing**: Every recommend/withdraw/rollback mutation runs under a single process-wide lock and reconstructs all downstream modules from the committed batch journal, so a concurrently published ranking can never mix pre- and post-withdrawal scores, gradients, or risk state. The kernel benchmark's latency and peak-memory envelope is preserved.
10. **Data-Driven Re-ranking Scope**: The system decides which octave bands to re-rank and emits an auditable rationale. A change to the global timbre-weight vector forces a full-harp re-score (the same weights multiply every candidate); when weights are unchanged, only octaves whose candidate set or normalization profile changed are re-scored and every other octave keeps its fixed string positions.

## HTTP API Specification

- `GET /healthz`: Liveness and active epoch summary.
- `GET /routes`: Machine-readable catalog of registered HTTP endpoints.
- `POST /api/v1/strings/recommend`: Ingest a candidate batch, score and rank Top-K gut strings, optionally step ranking weights, and commit a ledger receipt.
- `GET /api/v1/strings/state`: Inspect active epoch, ranking weights, current Top-K snapshot, quarantined lots, and committed receipt counts.
- `POST /api/v1/strings/rollback`: Roll back to a target epoch and fence all downstream modules.
- `POST /api/v1/strings/withdraw`: Late-retract a committed `batch_key`, rebuild scores and timbre weights from the surviving journal, and return the re-ranking scope decision.
- `POST /api/v1/strings/parity`: Execute the six-mode parity audit on supplied or default concert-harp candidates.

## CLI Specification

- `python3 -m harp_gutstring_match demo`: Run an end-to-end concert-harp pairing recommendation demonstration and emit JSON.
- `python3 -m harp_gutstring_match bench --items 600 --batches 12`: Run a `tracemalloc`-instrumented benchmark reporting throughput, P95 latency (ms), and peak memory (KiB).
- `python3 -m harp_gutstring_match fault-replay`: Run the six-mode parity, idempotency, withdrawal, rollback fencing, and quarantine verification suite.
- `python3 -m harp_gutstring_match serve --host 0.0.0.0 --port 8000`: Start the standard-library threaded HTTP server.

## Phase-2 Scope Boundaries

- Multi-tenant authentication and role-based workshop access control are deferred to Phase-2.
- Distributed multi-writer consensus across remote SQLite instances is out of scope for Phase-1; single-node WAL concurrency is enforced via `BEGIN IMMEDIATE`.
