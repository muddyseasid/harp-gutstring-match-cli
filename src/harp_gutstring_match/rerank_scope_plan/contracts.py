"""Contracts for data-driven octave re-ranking scope planning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class OctaveScopeEvidence:
    """Why a single octave band is included in (or excluded from) a re-ranking scope."""

    octave_band: int
    affected: bool
    reasons: tuple[str, ...]
    active_item_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-octave scope evidence into a JSON-safe mapping."""
        return {
            "octave_band": self.octave_band,
            "affected": self.affected,
            "reasons": list(self.reasons),
            "active_item_count": self.active_item_count,
        }


@dataclass(frozen=True)
class RerankScopePlan:
    """Deterministic decision describing which octave bands must be re-ranked."""

    changed_octaves: tuple[int, ...]
    rescored_octaves: tuple[int, ...]
    untouched_octaves: tuple[int, ...]
    full_rerank: bool
    rationale: str
    evidence: tuple[OctaveScopeEvidence, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the scope plan for API/CLI consumers."""
        return {
            "changed_octaves": list(self.changed_octaves),
            "rescored_octaves": list(self.rescored_octaves),
            "untouched_octaves": list(self.untouched_octaves),
            "full_rerank": self.full_rerank,
            "rationale": self.rationale,
            "evidence": [item.to_dict() for item in self.evidence],
        }
