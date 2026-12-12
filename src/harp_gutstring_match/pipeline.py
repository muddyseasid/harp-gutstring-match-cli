"""End-to-end orchestration pipeline wiring intake, normalization, ranking, risk, and ledger."""

from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import threading
from typing import Any, Sequence

from .harp_ckpt_ledger import (
    EpochConflictError,
    HarpCheckpointLedger,
    PayloadConflictError,
)
from .octave_shard_sum import MicroScoreEntry, OctaveShardReducer
from .octave_shard_sum.service import to_micro_int
from .rerank_scope_plan import RerankScopePlanner
from .snap_risk_gate import SnapRiskGate, SnapRiskPolicy
from .string_parity_audit import StringParityAuditor
from .string_pool_slice import (
    AcousticQuery,
    GutStringRecord,
    IntakePolicy,
    StringPoolSlicer,
)
from .tension_pitch_norm import NormConfig, TensionPitchNormalizer
from .timbre_rank_step import OptimizerPolicy, RankingWeights, TimbreRankOptimizer


def load_default_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load default JSON configuration from config/defaults.json when present."""
    candidate = config_path or (
        Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    )
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return {}


class HarpMatchPipeline:
    """Thread-safe coordinator across all seven harp gut-string ranking subpackages."""

    def __init__(
        self,
        db_path: str = ":memory:",
        config: dict[str, Any] | None = None,
    ) -> None:
        cfg = config if config is not None else load_default_config()
        intake_cfg = cfg.get("intake", {})
        norm_cfg = cfg.get("normalization", {})
        rank_cfg = cfg.get("ranking", {})
        opt_cfg = cfg.get("optimizer", {})
        risk_cfg = cfg.get("snap_risk", {})
        ledger_cfg = cfg.get("ledger", {})

        self._lock = threading.RLock()
        self._top_k = int(rank_cfg.get("top_k", 5))
        self._slicer = StringPoolSlicer(
            IntakePolicy(
                num_shards=int(intake_cfg.get("num_shards", 4)),
                min_gauge_mm=float(intake_cfg.get("min_gauge_mm", 0.45)),
                max_gauge_mm=float(intake_cfg.get("max_gauge_mm", 3.5)),
                min_humidity_pct=float(intake_cfg.get("min_humidity_pct", 10.0)),
                max_humidity_pct=float(intake_cfg.get("max_humidity_pct", 98.0)),
            )
        )
        self._normalizer = TensionPitchNormalizer(
            NormConfig(
                decimal_precision=int(norm_cfg.get("decimal_precision", 34)),
                zero_variance_eps=Decimal(str(norm_cfg.get("zero_variance_eps", "1e-9"))),
                default_scale=Decimal(str(norm_cfg.get("default_scale", "1.0"))),
            )
        )
        self._reducer = OctaveShardReducer(top_k=self._top_k)

        init_w_raw = rank_cfg.get("initial_weights")
        init_weights = (
            RankingWeights.from_dict(init_w_raw) if init_w_raw else RankingWeights()
        )
        self._optimizer = TimbreRankOptimizer(
            initial_weights=init_weights,
            policy=OptimizerPolicy(
                initial_lr=Decimal(str(opt_cfg.get("initial_lr", "0.05"))),
                decay_rate=Decimal(str(opt_cfg.get("decay_rate", "0.9"))),
                decay_every=int(opt_cfg.get("decay_every", 4)),
                max_grad_norm=Decimal(str(opt_cfg.get("max_grad_norm", "0.50"))),
            ),
        )
        self._risk_gate = SnapRiskGate(
            SnapRiskPolicy(
                high_humidity_threshold=float(risk_cfg.get("high_humidity_threshold", 68.0)),
                max_stress_index=float(risk_cfg.get("max_stress_index", 42.0)),
                quarantine_z_threshold=float(risk_cfg.get("quarantine_z_threshold", 2.75)),
                drift_alert_threshold=float(risk_cfg.get("drift_alert_threshold", 0.35)),
            )
        )
        self._ledger = HarpCheckpointLedger(
            db_path=db_path,
            initial_weights_json=json.dumps(init_weights.to_dict(), sort_keys=True),
            busy_timeout_ms=int(ledger_cfg.get("busy_timeout_ms", 5000)),
        )
        self._auditor = StringParityAuditor(top_k=self._top_k)
        self._scope_planner = RerankScopePlanner()
        self._initial_weights = init_weights
        self._optimizer_policy = OptimizerPolicy(
            initial_lr=Decimal(str(opt_cfg.get("initial_lr", "0.05"))),
            decay_rate=Decimal(str(opt_cfg.get("decay_rate", "0.9"))),
            decay_every=int(opt_cfg.get("decay_every", 4)),
            max_grad_norm=Decimal(str(opt_cfg.get("max_grad_norm", "0.50"))),
        )
        self._norm_config = NormConfig(
            decimal_precision=int(norm_cfg.get("decimal_precision", 34)),
            zero_variance_eps=Decimal(str(norm_cfg.get("zero_variance_eps", "1e-9"))),
            default_scale=Decimal(str(norm_cfg.get("default_scale", "1.0"))),
        )
        self._risk_policy = SnapRiskPolicy(
            high_humidity_threshold=float(risk_cfg.get("high_humidity_threshold", 68.0)),
            max_stress_index=float(risk_cfg.get("max_stress_index", 42.0)),
            quarantine_z_threshold=float(risk_cfg.get("quarantine_z_threshold", 2.75)),
            drift_alert_threshold=float(risk_cfg.get("drift_alert_threshold", 0.35)),
        )
        # Per-batch materialization cache. A batch's normalized compliance features depend
        # only on its own records/query plus the pool-wide octave profile version; caching
        # them turns each rebuild's expensive Decimal normalization into an O(chunk) intake
        # cost instead of re-normalizing the whole history on every commit (O(N^2) -> O(N)).
        self._material_cache: dict[str, dict[str, Any]] = {}
        # Pool-derived, order-invariant artifacts (risk decisions and normalization
        # profiles) keyed by the exact surviving candidate signature. A mutation changes
        # the signature, so stale entries are never reused.
        self._pool_cache: dict[tuple[Any, Any], Any] = {}

    def _profile_signature(
        self, profiles: dict[int, Any], octaves: Iterable[int]
    ) -> tuple[tuple[str, str, str, str], ...]:
        """Return a hashable signature of the octave profiles touching ``octaves``."""
        sig = []
        for oct_band in sorted(octaves):
            prof = profiles.get(oct_band)
            if prof is None:
                sig.append((str(oct_band), "", "", ""))
            else:
                sig.append(
                    (
                        str(oct_band),
                        str(prof.tension_median),
                        str(prof.tension_scale),
                        f"{prof.decay_median}|{prof.decay_scale}",
                    )
                )
        return tuple(sig)

    def _fresh_modules(
        self,
    ) -> tuple[TensionPitchNormalizer, OctaveShardReducer, TimbreRankOptimizer, SnapRiskGate]:
        """Construct pristine downstream modules for a deterministic journal rebuild."""
        return (
            TensionPitchNormalizer(self._norm_config),
            OctaveShardReducer(top_k=self._top_k),
            TimbreRankOptimizer(
                initial_weights=RankingWeights(
                    tension=self._initial_weights.tension,
                    decay=self._initial_weights.decay,
                    humidity=self._initial_weights.humidity,
                    varnish=self._initial_weights.varnish,
                ),
                policy=self._optimizer_policy,
            ),
            SnapRiskGate(self._risk_policy),
        )

    def _rebuild_from_journal(self) -> dict[str, Any]:
        """Reconstruct every downstream module from the committed journal.

        The rebuild is a pure function of the committed batch payloads: records are
        re-intake filtered, global octave normalization profiles are fit over the whole
        active pool, and learning steps are replayed in canonical epoch/batch order. The
        result therefore does not depend on how the same pool was partitioned, shuffled,
        sharded, or retracted, and a withdrawn batch leaves no trace in scores, weights,
        risk drift, or recommendations.
        """
        normalizer, reducer, optimizer, risk_gate = self._fresh_modules()
        journal = self._ledger.list_batch_journal()
        # Only the current surviving pool's derived artifacts are relevant; drop any
        # signatures from earlier pool states to keep cache memory bounded to one pool.
        self._pool_cache.clear()

        # Materialize and re-validate every committed batch through the same intake path.
        # Intake output for a given payload hash is immutable, so slicing/JSON decoding runs
        # once per batch and is reused across every subsequent rebuild.
        materialized: list[dict[str, Any]] = []
        all_accepted_records: list[GutStringRecord] = []
        for row in journal:
            batch_key = str(row["batch_key"])
            cache = self._material_cache.setdefault(batch_key, {})
            if cache.get("payload_hash") != row["payload_hash"]:
                payload = json.loads(row["payload_json"])
                query = AcousticQuery.from_dict(payload["query"])
                records = [GutStringRecord.from_dict(item) for item in payload["records"]]
                sliced = self._slicer.slice_pool(batch_key, records, query)
                cache.update(
                    {
                        "payload_hash": row["payload_hash"],
                        "query": query,
                        "valid_records": sliced.valid_records,
                    }
                )
            materialized.append(
                {
                    "batch_key": batch_key,
                    "epoch_id": int(row["epoch_id"]),
                    "apply_weight_step": bool(row["apply_weight_step"]),
                    "query": cache["query"],
                    "valid_records": cache["valid_records"],
                    "payload_hash": row["payload_hash"],
                }
            )
            all_accepted_records.extend(cache["valid_records"])

        # Global, order-invariant risk screening over the entire active candidate pool.
        # Quarantine decisions must not depend on which arrival chunk a lot happened to
        # ride in on, so evaluate the pool as one canonical population. The decision is a
        # pure function of the surviving payload set, so it is cached and only recomputed
        # when the active pool actually changes (commit/withdraw/rollback).
        canonical_pool = tuple(sorted(all_accepted_records, key=lambda r: r.canonical_key()))
        active_epoch_id = max((m["epoch_id"] for m in materialized), default=0)
        pool_sig = tuple(
            (r.canonical_key(), r.lot_id, r.gauge_mm, r.working_tension_kg, r.hall_humidity_pct)
            for r in canonical_pool
        )
        cached_risk = self._pool_cache.get(("risk", pool_sig))
        if cached_risk is not None:
            safe_keys = cached_risk["safe_keys"]
            global_risk = cached_risk["decision"]
        else:
            safe_pool, global_risk = risk_gate.evaluate_batch(
                active_epoch_id,
                list(canonical_pool),
            )
            safe_keys = {r.canonical_key() for r in safe_pool}
            self._pool_cache[("risk", pool_sig)] = {
                "safe_keys": safe_keys,
                "decision": global_risk,
            }

        # Two independent, order-invariant profile sets:
        #   * scoring profiles fit over the whole active candidate pool;
        #   * learning profiles fit only over batches that requested a weight step, so a
        #     no-step batch cannot move the timbre model by shifting standardization.
        score_pool_sig = tuple(sorted(safe_keys))
        scoring_profiles = self._pool_cache.get(("scoring", score_pool_sig))
        if scoring_profiles is None:
            scoring_profiles = normalizer.fit_all_octaves(
                [r for r in canonical_pool if r.canonical_key() in safe_keys]
            )
            self._pool_cache[("scoring", score_pool_sig)] = scoring_profiles
        learning_records = [
            rec
            for item in materialized
            if item["apply_weight_step"]
            for rec in item["valid_records"]
            if rec.canonical_key() in safe_keys
        ]
        learning_pool = tuple(sorted(learning_records, key=lambda r: r.canonical_key()))
        learn_pool_sig = tuple(sorted(r.canonical_key() for r in learning_pool))
        learning_profiles = self._pool_cache.get(("learning", learn_pool_sig))
        if learning_profiles is None:
            learning_profiles = normalizer.fit_all_octaves(learning_pool)
            self._pool_cache[("learning", learn_pool_sig)] = learning_profiles
        normalizer.pin_epoch_profiles(active_epoch_id, scoring_profiles)

        previous_weights = optimizer.weights
        learning_batch_count = sum(1 for item in materialized if item["apply_weight_step"])
        any_learning = bool(learning_pool)
        pooled_grad = [0, 0, 0, 0]
        pooled_samples = 0
        for item in materialized:
            epoch_id = item["epoch_id"]
            batch_records = [
                rec
                for rec in item["valid_records"]
                if rec.canonical_key() in safe_keys
            ]
            batch_octaves = {rec.octave_band for rec in batch_records}
            cache = self._material_cache.setdefault(item["batch_key"], {})

            score_sig = self._profile_signature(scoring_profiles, batch_octaves)
            if cache.get("score_sig") != score_sig:
                features = normalizer.normalize_batch(
                    batch_records, item["query"], profiles=scoring_profiles
                )
                # Persist the four 10^12 compliance parts per candidate so later weight
                # changes re-score with integer dot-products instead of Decimal work.
                cache["score_features"] = features
                cache["score_parts"] = [
                    (
                        feat.req_seq,
                        feat.string_sku,
                        feat.octave_band,
                        feat.lot_id,
                        (
                            to_micro_int(feat.tension_compliance),
                            to_micro_int(feat.decay_compliance),
                            to_micro_int(feat.humidity_compliance),
                            to_micro_int(feat.varnish_compliance),
                        ),
                    )
                    for feat in features
                ]
                cache["score_sig"] = score_sig

            weights_micro = tuple(to_micro_int(w) for w in optimizer.weights.as_tuple())
            micro_entries = [
                MicroScoreEntry(
                    batch_key=item["batch_key"],
                    epoch_id=epoch_id,
                    req_seq=req_seq,
                    string_sku=sku,
                    octave_band=oct_band,
                    lot_id=lot_id,
                    score_micro=reducer.score_micro_from_parts(parts, weights_micro),
                    tension_micro=parts[0],
                    decay_micro=parts[1],
                    humidity_micro=parts[2],
                    varnish_micro=parts[3],
                )
                for (req_seq, sku, oct_band, lot_id, parts) in cache["score_parts"]
            ]
            reducer.ingest_micro_entries(item["batch_key"], epoch_id, micro_entries)

            # Learning batches contribute exact integer micro-gradients computed against
            # the learning-only profiles. Integer addition is commutative and associative,
            # so the aggregate depends solely on the committed learning set -- never on
            # chunking, shuffle, arrival order, or the presence of no-step batches.
            if item["apply_weight_step"]:
                learn_sig = self._profile_signature(learning_profiles, batch_octaves)
                if cache.get("learn_sig") != learn_sig:
                    learning_features = normalizer.normalize_batch(
                        batch_records, item["query"], profiles=learning_profiles
                    )
                    cache["learn_features"] = learning_features
                    cache["learn_grad"] = optimizer.compute_batch_micro_gradient(
                        learning_features
                    )
                    cache["learn_sig"] = learn_sig
                batch_grad = cache["learn_grad"]
                for idx in range(4):
                    pooled_grad[idx] += batch_grad[idx]
                pooled_samples += len(cache["learn_features"])

        # A single listwise step from the pooled mean gradient makes the learned weights a
        # pure function of the active learning pool; with no learning batch they stay put.
        if any_learning:
            optimizer.apply_pooled_gradient(
                epoch_id=0,
                staged_grad_micro=pooled_grad,
                sample_count=pooled_samples,
                next_epoch_id=active_epoch_id,
            )
            # Reflect the number of committed learning batches so the step-decay schedule
            # stays a deterministic function of the journal rather than an in-memory count.
            optimizer.set_step_index(learning_batch_count)
        else:
            optimizer.advance_epoch(active_epoch_id)
            optimizer.set_step_index(0)

        self._normalizer = normalizer
        self._reducer = reducer
        self._optimizer = optimizer
        self._risk_gate = risk_gate

        weights_changed = optimizer.weights != previous_weights
        octave_counts = dict(
            (bucket.octave_band, bucket.item_count)
            for bucket in reducer.snapshot(k=self._top_k).octave_buckets
        )
        return {
            "weights_changed": weights_changed,
            "risk_decision": global_risk.to_dict(),
            "octave_counts": octave_counts,
            "active_octaves": tuple(sorted(octave_counts.keys())),
            "batch_count": len(materialized),
        }

    def recommend_batch(
        self,
        batch_key: str,
        records: Sequence[GutStringRecord],
        query: AcousticQuery,
        expected_epoch: int | None = None,
        apply_weight_step: bool = True,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Slice, journal, then deterministically rebuild scores, weights, and risk."""
        with self._lock:
            sliced = self._slicer.slice_pool(batch_key, records, query)
            active_epoch = self._ledger.get_active_epoch()
            target_expected = (
                active_epoch.epoch_id if expected_epoch is None else int(expected_epoch)
            )

            existing = self._ledger.get_receipt(batch_key)
            if existing is not None and existing.status == "COMMITTED":
                if existing.payload_hash != sliced.payload_hash:
                    raise PayloadConflictError(
                        f"Batch key {batch_key!r} conflicts with committed payload"
                    )
                snap = self._reducer.snapshot(k=top_k or self._top_k)
                return {
                    "batch_key": batch_key,
                    "replayed": True,
                    "epoch_id": active_epoch.epoch_id,
                    "payload_hash": sliced.payload_hash,
                    "ranking": snap.to_dict(),
                    "weights": self._optimizer.weights.to_dict(),
                    "quarantined_lots": list(self._risk_gate.quarantined_lots),
                }

            if active_epoch.epoch_id != target_expected:
                raise EpochConflictError(
                    f"Expected epoch {target_expected}, active epoch is {active_epoch.epoch_id}"
                )

            changed_octaves = tuple(
                sorted({rec.octave_band for rec in sliced.valid_records})
            )
            previous_weights = RankingWeights.from_dict(
                json.loads(active_epoch.weights_json)
            )

            next_epoch = active_epoch.epoch_id + 1
            # Reserve the epoch and receipt first; the deterministic rebuild below derives
            # every score/weight/risk value from the journal rather than incremental state.
            commit_out = self._ledger.commit_batch(
                batch_key=batch_key,
                expected_epoch=target_expected,
                payload_hash=sliced.payload_hash,
                item_count=len(sliced.valid_records),
                micro_score_delta=0,
                new_weights_json=active_epoch.weights_json,
                new_step_index=self._optimizer.step_index,
                new_total_micro_score=self._reducer.total_score_micro,
                new_active_count=self._reducer.active_count,
            )
            self._ledger.record_batch_journal(
                batch_key=batch_key,
                epoch_id=next_epoch,
                payload_hash=sliced.payload_hash,
                apply_weight_step=apply_weight_step,
                payload_json=json.dumps(
                    {"query": query.to_dict(), "records": [r.to_dict() for r in records]},
                    sort_keys=True,
                ),
            )

            rebuild_info = self._rebuild_from_journal()
            current_epoch = self._ledger.get_active_epoch()
            self._ledger.checkpoint_epoch_totals(
                epoch_id=current_epoch.epoch_id,
                weights_json=json.dumps(self._optimizer.weights.to_dict(), sort_keys=True),
                step_index=self._optimizer.step_index,
                total_micro_score=self._reducer.total_score_micro,
                active_count=self._reducer.active_count,
            )

            scope_plan = self._scope_planner.plan_scope(
                all_active_octaves=rebuild_info["active_octaves"],
                item_count_by_octave=rebuild_info["octave_counts"],
                changed_octaves=changed_octaves,
                weight_changed=self._optimizer.weights != previous_weights,
            )
            snap = self._reducer.snapshot(k=top_k or self._top_k)
            return {
                "batch_key": batch_key,
                "replayed": commit_out.replayed,
                "epoch_id": current_epoch.epoch_id,
                "payload_hash": sliced.payload_hash,
                "intake": {
                    "valid_count": len(sliced.valid_records),
                    "masked_padding": sliced.masked_padding_count,
                    "masked_inactive": sliced.masked_inactive_count,
                    "future_cutoff": sliced.future_cutoff_count,
                    "rejected_non_finite": list(sliced.rejected_non_finite),
                },
                "risk_decision": rebuild_info["risk_decision"],
                "ranking": snap.to_dict(),
                "weights": self._optimizer.weights.to_dict(),
                "rerank_scope": scope_plan.to_dict(),
            }

    def withdraw_batch(self, batch_key: str, reason: str = "late_retraction") -> dict[str, Any]:
        """Retract a committed batch and rebuild state so it leaves no learning trace."""
        with self._lock:
            previous_weights = self._optimizer.weights
            previous_octaves = tuple(
                bucket.octave_band
                for bucket in self._reducer.snapshot(k=self._top_k).octave_buckets
            )

            # The ledger marks the receipt withdrawn and removes the journal row; the
            # rebuild then proves the batch's scores, gradients, weights, and risk drift
            # are all gone rather than merely subtracting a score total.
            record = self._ledger.withdraw_batch(
                batch_key=batch_key,
                reason=reason,
                updated_total_micro_score=self._reducer.total_score_micro,
                updated_active_count=self._reducer.active_count,
            )
            self._material_cache.pop(batch_key, None)
            rebuild_info = self._rebuild_from_journal()
            current_epoch = self._ledger.get_active_epoch()
            self._ledger.checkpoint_epoch_totals(
                epoch_id=current_epoch.epoch_id,
                weights_json=json.dumps(self._optimizer.weights.to_dict(), sort_keys=True),
                step_index=self._optimizer.step_index,
                total_micro_score=self._reducer.total_score_micro,
                active_count=self._reducer.active_count,
            )

            scope_plan = self._scope_planner.plan_scope(
                all_active_octaves=rebuild_info["active_octaves"],
                item_count_by_octave=rebuild_info["octave_counts"],
                changed_octaves=previous_octaves,
                weight_changed=self._optimizer.weights != previous_weights,
                profile_changed_octaves=previous_octaves,
            )
            return {
                "batch_key": record.batch_key,
                "withdrawn_at_epoch": record.withdrawn_at_epoch,
                "reason": record.reason,
                "total_score_micro": self._reducer.total_score_micro,
                "active_count": self._reducer.active_count,
                "weights": self._optimizer.weights.to_dict(),
                "ranking": self._reducer.snapshot(k=self._top_k).to_dict(),
                "rerank_scope": scope_plan.to_dict(),
            }

    def rollback_version(self, target_epoch: int) -> dict[str, Any]:
        """Roll back the ledger, then rebuild all fenced modules from the surviving journal."""
        with self._lock:
            outcome = self._ledger.rollback_to_epoch(target_epoch)
            surviving = {str(row["batch_key"]) for row in self._ledger.list_batch_journal()}
            for stale_key in [k for k in self._material_cache if k not in surviving]:
                self._material_cache.pop(stale_key, None)
            rebuild_info = self._rebuild_from_journal()
            restored_weights = self._optimizer.weights
            self._ledger.checkpoint_epoch_totals(
                epoch_id=target_epoch,
                weights_json=json.dumps(restored_weights.to_dict(), sort_keys=True),
                step_index=self._optimizer.step_index,
                total_micro_score=self._reducer.total_score_micro,
                active_count=self._reducer.active_count,
            )
            return {
                "previous_epoch_id": outcome.previous_epoch_id,
                "restored_epoch_id": target_epoch,
                "rolled_back_batches": list(outcome.rolled_back_batches),
                "rebuilt_batch_count": rebuild_info["batch_count"],
                "released_quarantined_lots": list(self._risk_gate.quarantined_lots),
                "weights": restored_weights.to_dict(),
                "total_score_micro": self._reducer.total_score_micro,
            }

    def snapshot_state(self, top_k: int | None = None) -> dict[str, Any]:
        """Return full observable pipeline state across ledger, reducer, optimizer, and risk."""
        with self._lock:
            active_epoch = self._ledger.get_active_epoch()
            receipts = self._ledger.list_receipts()
            withdrawn = self._ledger.list_withdrawn()
            snap = self._reducer.snapshot(k=top_k or self._top_k)
            return {
                "active_epoch": active_epoch.to_dict(),
                "journal_mode": self._ledger.journal_mode,
                "weights": self._optimizer.weights.to_dict(),
                "staged_gradient_samples": self._optimizer.staged_summary().staged_count,
                "quarantined_lots": list(self._risk_gate.quarantined_lots),
                "ranking": snap.to_dict(),
                "receipt_count": len(receipts),
                "withdrawn_count": len(withdrawn),
            }

    def run_parity_audit(
        self,
        records: Sequence[GutStringRecord] | None = None,
        query: AcousticQuery | None = None,
        micro_batch_size: int = 3,
    ) -> dict[str, Any]:
        """Run six-mode determinism audit and return JSON-serializable report."""
        return self._auditor.run_six_mode_parity(
            records=records, query=query, micro_batch_size=micro_batch_size
        ).to_dict()

    def close(self) -> None:
        """Close SQLite ledger resources."""
        with self._lock:
            self._ledger.close()
