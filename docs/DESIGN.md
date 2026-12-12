# Concert-Harp Gut-String Matching Architecture Design

## System Overview

`harp_gutstring_match` is a pure Python 3.11 search and recommendation ranking engine built for concert-harp luthiers and stringing workshops. When replacing natural gut strings across octaves 1 through 5 (or tuning hybrid upper-bass registers), matching a candidate string requires balancing working tension (kg), string gauge (mm), harmonic sustain decay (ms), hall relative humidity (%), and varnish finish while keeping recommendations reproducible regardless of how candidate batches are partitioned, reordered, sharded, or padded.

## Module Architecture and Dependency Direction

The codebase is organized into seven physically isolated subpackages under `src/harp_gutstring_match/`, linked strictly as a directed acyclic graph:

1. `string_pool_slice`: Candidate intake, causal inventory cutoff enforcement, padding and discontinued-item mask isolation, non-finite sentinel rejection, and canonical `(octave_band, string_sku, req_seq)` shard routing.
2. `tension_pitch_norm`: Median-centered offset-invariant standardization for working tension and harmonic decay, with zero-variance and empty-octave safe guards and epoch-fenced reference profiles.
3. `octave_shard_sum`: Fixed-point integer (`10^12` micro-score units) associative candidate score and feature reduction, deterministic canonical tie-breaking Top-K ranking, and exact late-set retraction.
4. `timbre_rank_step`: Listwise normalized ranking-weight micro-batch gradient accumulator with norm clipping, step-decay schedule, optimistic epoch fencing, and atomic staged-buffer purge on rollback.
5. `snap_risk_gate`: Cross-batch high-humidity break-risk drift monitor, overflow/underflow-safe normalized shard weighting, brittle-lot quarantine, and epoch-fenced acoustic policy state.
6. `harp_ckpt_ledger`: SQLite WAL persistence ledger (`harp_epochs`, `string_rank_receipts`, `withdrawn_sets`) using `BEGIN IMMEDIATE` write locks, optimistic epoch validation, idempotent replay vs payload-conflict checks, late batch withdrawal, and version rollback.
7. `string_parity_audit`: Six-mode execution parity verifier (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), rollback and withdrawal fault-replay harness, and `tracemalloc`-instrumented O(N) memory benchmark runner.

Top-level entrypoints (`pipeline.py`, `http_api.py`, `cli.py`, `__main__.py`) orchestrate the seven subpackages without circular imports.

## Numerical Determinism and State Consistency

- **Batch and Permutation Invariance**: Candidate scores and staged gradient updates are mapped into exact arbitrary-precision integer micro-units (`10^12` scale). Because integer addition is strictly commutative and associative, identical candidate pools produce bit-identical total scores, Top-K rankings, and weight updates across single-item, micro-batch, full-batch, shuffled, sharded, and padded execution modes.
- **Offset Invariance**: Standardization centers every tension and harmonic-decay vector around its high-precision `Decimal` median before computing dispersion, avoiding precision collapse when telemetry sensors carry large baseline offsets (such as `+1e9`).
- **Safe Normalization and Risk Weighting**: Listwise score probabilities and shard risk weights shift raw logits by the group maximum before exponentiation, preventing overflow or underflow on extreme input magnitudes.
- **Atomic Cross-Module Rollback Fencing**: Rolling back the SQLite WAL ledger to an earlier epoch atomically resets downstream reference profiles in `tension_pitch_norm`, score accumulators in `octave_shard_sum`, staged micro-gradients and weights in `timbre_rank_step`, and drift/quarantine records in `snap_risk_gate`.

## Journal-Derived Materialized View and Withdrawal Purity

Every committed batch stores its immutable intake payload in a `batch_journal` ledger table alongside the existing receipt. Each recommend, withdrawal, and rollback mutation reconstructs the normalizer, reducer, optimizer, and risk gate from that journal through one deterministic pipeline:

1. **Canonical intake**: payloads are re-validated and canonically ordered by `(octave_band, string_sku, req_seq)`, independent of arrival order.
2. **Pool-wide risk and profiles**: snap-risk quarantine and the octave tension/decay reference profiles are fit over the whole surviving active pool, so a lot's z-score or an octave's median never depends on which chunk a record arrived in.
3. **Two profile scopes**: scoring profiles cover the entire active pool, while timbre-learning profiles cover only batches that requested a weight step; a no-step batch therefore cannot shift the learned model by changing standardization.
4. **Pooled exact micro-gradients**: each learning batch's 10^12 integer micro-gradient is computed once and summed; integer addition is commutative and associative, and a single listwise step applies the pooled mean. Re-partitioning, shuffling, sharding, or padding the same pool reproduces identical weights and rankings.
5. **Integer-only rescoring**: each candidate caches its four quantized compliance feature parts, so weight changes recompute micro-scores with integer dot-products.

Withdrawal deletes the batch's journal row and reruns the reconstruction, which provably removes its scores, gradients, weights, profile influence, and risk drift — the surviving state equals a run that never saw the batch. Per-batch normalized features, gradients, and pool-derived risk/profile artifacts are memoized and keyed by canonical signatures, so repeated rebuilds avoid redundant Decimal normalization while remaining bit-identical to a cold reconstruction.

## Octave Re-ranking Scope Planning

The `rerank_scope_plan` subpackage answers the full-harp re-rank versus targeted fix trade-off with auditable rules. The global ranking-weight vector is the only state coupling all octaves, so a weight change mandates re-scoring every band (with canonical tie-breaking preserving unchanged positions); otherwise only octaves whose candidate set or independent normalization profile changed are re-scored and the remaining octaves keep their fixed string positions. The decision is returned as a `RerankScopePlan` with per-octave evidence and a human-readable rationale.

## Phase-2 Evolution Hooks

The current release establishes the core single-node deterministic ranking kernel. The following neutral extension boundaries are intentionally left for Phase-2 work:

- **Multi-Instrument Soundboard Acoustic Profiles**: `AcousticQuery` carries a `harp_model` identifier; Phase-2 can attach per-model bridge impedance curves without altering the core fixed-point score reducer contract.
- **Asynchronous Cross-Workshop Shard Replication**: `harp_ckpt_ledger` records deterministic `payload_hash` and `epoch_id` transitions suitable for log shipping to read-only workshop replicas in a future distributed deployment.
- **Seasonal Humidity Drift Forecasting**: `SnapRiskGate` currently tracks per-epoch mean stress drift; Phase-2 can plug a multi-week seasonal humidity curve into the policy threshold hook.
