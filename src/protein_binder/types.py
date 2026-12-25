"""Core data types.

Every type here is JSON-serialisable through :func:`to_dict` so that runs can be
replayed from disk and so the MCP tools can return summaries without carrying
coordinates. Structures live on disk and are referenced by handle.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from enum import Enum, StrEnum
from typing import Any


class Stage(StrEnum):
    """The pipeline stages that can be charged to the GPU budget."""

    DIFFUSE = "diffuse"
    DESIGN = "design"
    PREDICT = "predict"
    AFFINITY = "affinity"


@dataclass(frozen=True)
class TargetSpec:
    """The target protein and the surface we are asked to bind."""

    name: str
    pdb_path: str
    target_chain: str
    hotspots: tuple[str, ...]
    """Hotspot residues as ``<chain><resi>`` tokens, e.g. ``("A451", "A452")``."""
    reference_complex: str | None = None
    reference_binder_chain: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "hotspots": list(self.hotspots)}


@dataclass(frozen=True)
class BackboneHandle:
    """A generated backbone. ``path`` is on disk; coordinates are never returned."""

    backbone_id: str
    path: str
    length: int
    round_index: int
    family: str | None = None
    """Optional provenance label: which parameter setting produced it.

    In the simulated backend this is the latent epitope family and is used only
    by the simulator and by diversity bookkeeping, never by a policy.
    """

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SequenceResult:
    """One ProteinMPNN sequence for a backbone."""

    design_id: str
    backbone_id: str
    sequence: str
    mpnn_score: float
    """ProteinMPNN negative log-likelihood per residue. Lower is better."""

    @property
    def length(self) -> int:
        return len(self.sequence)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "length": self.length}


@dataclass(frozen=True)
class ComplexScores:
    """The five numbers ``predict_complex`` returns in place of a structure."""

    plddt: float
    ptm: float
    iptm: float
    interface_pae: float
    binder_rmsd: float
    """Design-to-refold CA RMSD of the binder chain, in angstroms."""
    model: str = "unknown"
    """Which refolding model produced these, so verdicts are never mixed."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AffinityScores:
    predicted_affinity: float
    """Boltz-2 affinity readout. Units follow the backend and are recorded in
    ``units``; do not compare across backends."""
    confidence: float
    units: str = "log10_ic50_uM"
    model: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FilterVerdict:
    """Per-design filter outcome, with every filter's own verdict kept."""

    passed: bool
    per_filter: Mapping[str, bool]
    threshold_set: str

    @property
    def failed_filters(self) -> tuple[str, ...]:
        return tuple(name for name, ok in self.per_filter.items() if not ok)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "per_filter": dict(self.per_filter),
            "threshold_set": self.threshold_set,
            "failed_filters": list(self.failed_filters),
        }


@dataclass
class DesignRecord:
    """A single candidate binder and everything known about it."""

    design_id: str
    run_id: str
    round_index: int
    backbone_id: str
    sequence: str
    mpnn_score: float
    family: str | None = None
    scores: ComplexScores | None = None
    affinity: AffinityScores | None = None
    verdict: FilterVerdict | None = None

    @property
    def length(self) -> int:
        return len(self.sequence)

    def to_dict(self) -> dict[str, Any]:
        return {
            "design_id": self.design_id,
            "run_id": self.run_id,
            "round_index": self.round_index,
            "backbone_id": self.backbone_id,
            "family": self.family,
            "sequence": self.sequence,
            "length": self.length,
            "mpnn_score": self.mpnn_score,
            "scores": self.scores.to_dict() if self.scores else None,
            "affinity": self.affinity.to_dict() if self.affinity else None,
            "verdict": self.verdict.to_dict() if self.verdict else None,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DesignRecord:
        scores = raw.get("scores")
        affinity = raw.get("affinity")
        verdict = raw.get("verdict")
        return cls(
            design_id=raw["design_id"],
            run_id=raw["run_id"],
            round_index=raw["round_index"],
            backbone_id=raw["backbone_id"],
            family=raw.get("family"),
            sequence=raw["sequence"],
            mpnn_score=raw["mpnn_score"],
            scores=ComplexScores(**_without(scores, ())) if scores else None,
            affinity=AffinityScores(**affinity) if affinity else None,
            verdict=(
                FilterVerdict(
                    passed=verdict["passed"],
                    per_filter=dict(verdict["per_filter"]),
                    threshold_set=verdict["threshold_set"],
                )
                if verdict
                else None
            ),
        )


def _without(raw: Mapping[str, Any] | None, drop: Iterable[str]) -> dict[str, Any]:
    if raw is None:
        return {}
    dropped = set(drop)
    return {k: v for k, v in raw.items() if k not in dropped}


@dataclass(frozen=True)
class RoundPlan:
    """What one design round will sample.

    This is the unit a policy adapts between rounds. ``stated_reason`` and
    ``evidence`` are carried into the decision log unchanged: they are the
    policy's own account of why it chose these parameters, written at decision
    time so it can be checked against the scores afterwards.
    """

    n_backbones: int
    seqs_per_backbone: int
    length_range: tuple[int, int]
    temperature: float
    hotspots: tuple[str, ...]
    stated_reason: str = ""
    evidence: Mapping[str, Any] = field(default_factory=dict)
    reuse_backbones: tuple[str, ...] = ()
    """Backbones to design more sequences for instead of diffusing new ones."""
    score_affinity: bool = False

    @property
    def n_designs(self) -> int:
        n_sources = len(self.reuse_backbones) or self.n_backbones
        return n_sources * self.seqs_per_backbone

    def parameters(self) -> dict[str, Any]:
        """The tunable knobs only, for thrash detection and logging."""
        return {
            "n_backbones": self.n_backbones,
            "seqs_per_backbone": self.seqs_per_backbone,
            "length_range": list(self.length_range),
            "temperature": self.temperature,
            "hotspots": list(self.hotspots),
            "reuse_backbones": list(self.reuse_backbones),
            "score_affinity": self.score_affinity,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.parameters(),
            "stated_reason": self.stated_reason,
            "evidence": dict(self.evidence),
        }

    def with_reason(self, reason: str, **evidence: Any) -> RoundPlan:
        return replace(self, stated_reason=reason, evidence=dict(evidence))


@dataclass
class RoundSummary:
    """What a finished round produced, as the policy sees it."""

    round_index: int
    plan: RoundPlan
    n_designs: int
    n_passing: int
    gpu_seconds: float
    best_interface_pae: float | None
    median_interface_pae: float | None
    best_plddt: float | None
    median_plddt: float | None
    per_filter_pass: Mapping[str, int]
    backbones: tuple[str, ...] = ()
    passing_backbones: tuple[str, ...] = ()
    best_by_backbone: Mapping[str, float] = field(default_factory=dict)
    """Best (lowest) interface pAE seen for each backbone in this round."""

    @property
    def pass_rate(self) -> float:
        return self.n_passing / self.n_designs if self.n_designs else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "plan": self.plan.to_dict(),
            "n_designs": self.n_designs,
            "n_passing": self.n_passing,
            "pass_rate": self.pass_rate,
            "gpu_seconds": self.gpu_seconds,
            "best_interface_pae": self.best_interface_pae,
            "median_interface_pae": self.median_interface_pae,
            "best_plddt": self.best_plddt,
            "median_plddt": self.median_plddt,
            "per_filter_pass": dict(self.per_filter_pass),
            "backbones": list(self.backbones),
            "passing_backbones": list(self.passing_backbones),
            "best_by_backbone": dict(self.best_by_backbone),
        }


@dataclass
class Decision:
    """One record of the decision log, exactly the schema in SPEC.md."""

    round: int
    tool: str
    params: Mapping[str, Any]
    evidence: Mapping[str, Any]
    stated_reason: str
    gpu_seconds: float
    budget_remaining_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "tool": self.tool,
            "params": _jsonable(self.params),
            "evidence": _jsonable(self.evidence),
            "stated_reason": self.stated_reason,
            "gpu_seconds": round(self.gpu_seconds, 3),
            "budget_remaining_s": round(self.budget_remaining_s, 3),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Decision:
        return cls(
            round=raw["round"],
            tool=raw["tool"],
            params=dict(raw.get("params", {})),
            evidence=dict(raw.get("evidence", {})),
            stated_reason=raw.get("stated_reason", ""),
            gpu_seconds=float(raw.get("gpu_seconds", 0.0)),
            budget_remaining_s=float(raw.get("budget_remaining_s", 0.0)),
        )


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, 6)
    if isinstance(value, Enum):
        return value.value
    return value
