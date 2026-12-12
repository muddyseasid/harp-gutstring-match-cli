"""Deterministic octave re-ranking scope planner with explicit decision rationale.

The planner answers the "full re-rank vs. only fix the new strings" trade-off with
auditable rules instead of a hard-coded policy:

* Octaves that gained or lost candidates are always re-scored: their Top-K slots and
  octave aggregates change even if ranking weights never move.
* When ranking weights (the learned timbre model) change, *every* octave is re-scored
  because the global weight vector multiplies every candidate's features; leaving
  untouched octaves on stale scores would freeze in bias ("只修新弦留下偏差").
* A global normalization-profile change of an octave likewise forces that octave to be
  re-scored, because standardized compliance features shifted.
* Otherwise untouched octaves keep their already-fixed string positions, avoiding the
  churn of a full-harp re-rank ("全琴重排会让已定弦位跟着换弦").

All decisions are pure functions of canonical octave sets, so the plan is independent of
batch arrival order or sharding.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from .contracts import OctaveScopeEvidence, RerankScopePlan


class RerankScopePlanner:
    """Decide the minimal-but-correct set of octave bands to re-rank."""

    def plan_scope(
        self,
        *,
        all_active_octaves: Iterable[int],
        item_count_by_octave: Mapping[int, int],
        changed_octaves: Sequence[int],
        weight_changed: bool,
        profile_changed_octaves: Sequence[int] = (),
    ) -> RerankScopePlan:
        """Compute the re-ranking scope and per-octave evidence deterministically.

        Octave normalization profiles are fitted independently per band, so a profile can
        only shift in an octave whose candidate set changed. The only state that couples
        all octaves is the global ranking-weight vector; therefore a weight change is the
        sole condition that forces a full-harp re-rank.
        """
        active = tuple(sorted(int(o) for o in all_active_octaves))
        changed = tuple(sorted({int(o) for o in changed_octaves}))
        profile_changed = tuple(sorted({int(o) for o in profile_changed_octaves}))
        changed_set = set(changed)
        profile_set = set(profile_changed)

        evidence: list[OctaveScopeEvidence] = []
        for oct_band in active:
            reasons: list[str] = []
            if oct_band in changed_set:
                reasons.append("candidate_set_changed")
            if oct_band in profile_set:
                reasons.append("normalization_profile_changed")
            if weight_changed:
                reasons.append("global_timbre_weights_changed")
            affected = bool(reasons)
            evidence.append(
                OctaveScopeEvidence(
                    octave_band=oct_band,
                    affected=affected,
                    reasons=tuple(reasons),
                    active_item_count=int(item_count_by_octave.get(oct_band, 0)),
                )
            )

        if weight_changed:
            rescored = active
            untouched: tuple[int, ...] = ()
            full_rerank = True
            rationale = (
                "Learned timbre ranking weights changed; the same weight vector scores every "
                "candidate across all octaves, so all octave bands are re-scored to avoid stale "
                "bias while canonical tie-breaking keeps unchanged positions stable."
            )
        else:
            targeted = tuple(sorted(changed_set | (profile_set & set(active))))
            rescored = targeted
            untouched = tuple(o for o in active if o not in set(targeted))
            full_rerank = False
            rationale = (
                "Ranking weights are unchanged and octave normalization profiles are independent "
                "per band, so only octaves whose candidate set or profile changed are re-scored; "
                "every other octave keeps its already-fixed string positions."
            )

        return RerankScopePlan(
            changed_octaves=changed,
            rescored_octaves=rescored,
            untouched_octaves=untouched,
            full_rerank=full_rerank,
            rationale=rationale,
            evidence=tuple(evidence),
        )
