"""Success filters.

Thresholds come from published work rather than being invented here, so results
stay comparable to the literature. Every number in :data:`PUBLISHED_SETS` is
tagged with the source it was read from, and each carries ``verified: False``
until it has been checked against the primary text — see ``docs/thresholds.md``.
The filter code is deliberately dumb: a threshold, a comparison, a verdict.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from .types import ComplexScores, DesignRecord, FilterVerdict

# Filter names are stable identifiers: they appear in the per-filter breakdown
# returned by apply_filters, in the decision log and in the results table.
INTERFACE_PAE = "interface_pae"
SELF_CONSISTENCY = "self_consistency_rmsd"
PTM = "ptm"
IPTM = "iptm"
PLDDT = "plddt"

ALL_FILTERS = (INTERFACE_PAE, SELF_CONSISTENCY, PTM, IPTM, PLDDT)


@dataclass(frozen=True)
class ThresholdSet:
    """A named set of thresholds, with provenance.

    A threshold of ``None`` disables that filter, which is how a set that only
    covers part of the criteria (e.g. Bennett's interface pAE alone) is
    expressed without inventing values for the rest.
    """

    name: str
    max_interface_pae: float | None = None
    max_binder_rmsd: float | None = None
    min_ptm: float | None = None
    min_iptm: float | None = None
    min_plddt: float | None = None
    sources: Mapping[str, str] = field(default_factory=dict)
    verified: bool = False
    """True only once every threshold has been confirmed against the primary
    text. SPEC.md requires this before publishing any number derived from it."""
    notes: str = ""

    def active_filters(self) -> tuple[str, ...]:
        active = []
        if self.max_interface_pae is not None:
            active.append(INTERFACE_PAE)
        if self.max_binder_rmsd is not None:
            active.append(SELF_CONSISTENCY)
        if self.min_ptm is not None:
            active.append(PTM)
        if self.min_iptm is not None:
            active.append(IPTM)
        if self.min_plddt is not None:
            active.append(PLDDT)
        return tuple(active)

    def evaluate(self, scores: ComplexScores) -> FilterVerdict:
        """Apply every active filter to one design's scores."""
        per_filter: dict[str, bool] = {}
        if self.max_interface_pae is not None:
            per_filter[INTERFACE_PAE] = scores.interface_pae < self.max_interface_pae
        if self.max_binder_rmsd is not None:
            per_filter[SELF_CONSISTENCY] = scores.binder_rmsd < self.max_binder_rmsd
        if self.min_ptm is not None:
            per_filter[PTM] = scores.ptm > self.min_ptm
        if self.min_iptm is not None:
            per_filter[IPTM] = scores.iptm > self.min_iptm
        if self.min_plddt is not None:
            per_filter[PLDDT] = scores.plddt > self.min_plddt
        return FilterVerdict(
            passed=all(per_filter.values()) if per_filter else False,
            per_filter=per_filter,
            threshold_set=self.name,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "max_interface_pae": self.max_interface_pae,
            "max_binder_rmsd": self.max_binder_rmsd,
            "min_ptm": self.min_ptm,
            "min_iptm": self.min_iptm,
            "min_plddt": self.min_plddt,
            "sources": dict(self.sources),
            "verified": self.verified,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ThresholdSet:
        known = {
            "name",
            "max_interface_pae",
            "max_binder_rmsd",
            "min_ptm",
            "min_iptm",
            "min_plddt",
            "sources",
            "verified",
            "notes",
        }
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown threshold set keys: {sorted(unknown)}")
        return cls(
            name=raw["name"],
            max_interface_pae=raw.get("max_interface_pae"),
            max_binder_rmsd=raw.get("max_binder_rmsd"),
            min_ptm=raw.get("min_ptm"),
            min_iptm=raw.get("min_iptm"),
            min_plddt=raw.get("min_plddt"),
            sources=dict(raw.get("sources", {})),
            verified=bool(raw.get("verified", False)),
            notes=raw.get("notes", ""),
        )


_BENNETT = "Bennett et al. 2022, biorxiv 2022.06.15.495993"
_BOLTZDESIGN = "BoltzDesign1, biorxiv 2025.04.06.647261"
_BINDCRAFT = "BindCraft-style composite, arxiv 2605.11189"

PUBLISHED_SETS: dict[str, ThresholdSet] = {
    "bennett_ipae": ThresholdSet(
        name="bennett_ipae",
        max_interface_pae=10.0,
        sources={INTERFACE_PAE: _BENNETT},
        notes=(
            "Interface pAE alone. Bennett et al. report designs under this "
            "threshold had close to ten times the experimental success rate of "
            "the overall population, which is why it anchors the default set."
        ),
    ),
    "self_consistency": ThresholdSet(
        name="self_consistency",
        max_binder_rmsd=2.0,
        sources={SELF_CONSISTENCY: _BOLTZDESIGN},
        notes="Design-to-refold CA RMSD of the binder chain only.",
    ),
    "bindcraft_composite": ThresholdSet(
        name="bindcraft_composite",
        min_ptm=0.55,
        min_iptm=0.5,
        min_plddt=80.0,
        sources={PTM: _BINDCRAFT, IPTM: _BINDCRAFT, PLDDT: _BINDCRAFT},
        notes="Confidence composite; says nothing about the interface on its own.",
    ),
    # The default is the conjunction of all three published sets. This is the
    # set the primary metric is reported against.
    "default": ThresholdSet(
        name="default",
        max_interface_pae=10.0,
        max_binder_rmsd=2.0,
        min_ptm=0.55,
        min_iptm=0.5,
        min_plddt=80.0,
        sources={
            INTERFACE_PAE: _BENNETT,
            SELF_CONSISTENCY: _BOLTZDESIGN,
            PTM: _BINDCRAFT,
            IPTM: _BINDCRAFT,
            PLDDT: _BINDCRAFT,
        },
        notes="Conjunction of the three published sets; the primary metric uses this.",
    ),
}


def get_threshold_set(name: str, overrides: Mapping[str, Any] | None = None) -> ThresholdSet:
    """Look up a published set by name, optionally overriding single thresholds.

    An override produces a set whose name is suffixed so that no result is ever
    reported as if it came from the published thresholds unchanged.
    """
    try:
        base = PUBLISHED_SETS[name]
    except KeyError:
        known = ", ".join(sorted(PUBLISHED_SETS))
        raise KeyError(f"unknown threshold set {name!r}; known sets: {known}") from None
    if not overrides:
        return base
    allowed = {
        "max_interface_pae",
        "max_binder_rmsd",
        "min_ptm",
        "min_iptm",
        "min_plddt",
    }
    bad = set(overrides) - allowed
    if bad:
        raise ValueError(f"cannot override {sorted(bad)}; overridable: {sorted(allowed)}")
    return replace(
        base,
        name=f"{base.name}+override",
        verified=False,
        notes=(base.notes + " Thresholds overridden locally; not the published set.").strip(),
        **{k: float(v) for k, v in overrides.items()},
    )


@dataclass(frozen=True)
class FilterReport:
    """The aggregate ``apply_filters`` returns."""

    threshold_set: str
    n_scored: int
    n_unscored: int
    n_passed: int
    n_failed: int
    per_filter: Mapping[str, dict[str, int]]
    sole_failure_counts: Mapping[str, int]
    """How many designs failed exactly one filter, by which filter it was.

    This is the breakdown that tells an agent whether it is one metric away
    from a pass or failing everything, and it is the number most likely to
    mislead it, so it is logged as evidence whenever a policy reads it.
    """
    passing_design_ids: tuple[str, ...]

    @property
    def pass_rate(self) -> float:
        return self.n_passed / self.n_scored if self.n_scored else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold_set": self.threshold_set,
            "n_scored": self.n_scored,
            "n_unscored": self.n_unscored,
            "n_passed": self.n_passed,
            "n_failed": self.n_failed,
            "pass_rate": round(self.pass_rate, 6),
            "per_filter": {k: dict(v) for k, v in self.per_filter.items()},
            "sole_failure_counts": dict(self.sole_failure_counts),
            "passing_design_ids": list(self.passing_design_ids),
        }


def apply_filters(
    designs: Iterable[DesignRecord],
    thresholds: ThresholdSet,
    *,
    annotate: bool = True,
) -> FilterReport:
    """Score a population against a threshold set and summarise the outcome.

    Designs without complex scores are counted as ``n_unscored`` and excluded
    from the pass rate rather than counted as failures: an unscored design has
    not been given the chance to fail, and folding it into the denominator
    would quietly flatter or punish an arm depending on how far its last round
    got before the budget ran out.
    """
    designs = list(designs)
    active = thresholds.active_filters()
    per_filter: dict[str, dict[str, int]] = {name: {"passed": 0, "failed": 0} for name in active}
    sole_failures: Counter[str] = Counter()
    passing: list[str] = []
    n_scored = 0
    n_unscored = 0

    for design in designs:
        if design.scores is None:
            n_unscored += 1
            continue
        n_scored += 1
        verdict = thresholds.evaluate(design.scores)
        if annotate:
            design.verdict = verdict
        for name, ok in verdict.per_filter.items():
            per_filter[name]["passed" if ok else "failed"] += 1
        failed = verdict.failed_filters
        if len(failed) == 1:
            sole_failures[failed[0]] += 1
        if verdict.passed:
            passing.append(design.design_id)

    return FilterReport(
        threshold_set=thresholds.name,
        n_scored=n_scored,
        n_unscored=n_unscored,
        n_passed=len(passing),
        n_failed=n_scored - len(passing),
        per_filter=per_filter,
        sole_failure_counts={name: sole_failures.get(name, 0) for name in active},
        passing_design_ids=tuple(passing),
    )


def summarise_scores(designs: Sequence[DesignRecord]) -> dict[str, Any]:
    """Score distributions for ``get_run_summary``.

    Quantiles rather than raw values: the point of the tool surface is that a
    policy reads summary statistics, not per-design dumps.
    """
    scored = [d for d in designs if d.scores is not None]
    if not scored:
        return {"n_scored": 0}

    def dist(values: Sequence[float]) -> dict[str, float]:
        ordered = sorted(values)
        return {
            "min": round(ordered[0], 4),
            "p25": round(_quantile(ordered, 0.25), 4),
            "median": round(_quantile(ordered, 0.5), 4),
            "p75": round(_quantile(ordered, 0.75), 4),
            "max": round(ordered[-1], 4),
            "mean": round(sum(ordered) / len(ordered), 4),
        }

    return {
        "n_scored": len(scored),
        INTERFACE_PAE: dist([d.scores.interface_pae for d in scored]),  # type: ignore[union-attr]
        PLDDT: dist([d.scores.plddt for d in scored]),  # type: ignore[union-attr]
        PTM: dist([d.scores.ptm for d in scored]),  # type: ignore[union-attr]
        IPTM: dist([d.scores.iptm for d in scored]),  # type: ignore[union-attr]
        SELF_CONSISTENCY: dist([d.scores.binder_rmsd for d in scored]),  # type: ignore[union-attr]
        "mpnn_score": dist([d.mpnn_score for d in scored]),
    }


def _quantile(ordered: Sequence[float], q: float) -> float:
    if not ordered:
        raise ValueError("empty sequence")
    if len(ordered) == 1:
        return float(ordered[0])
    pos = q * (len(ordered) - 1)
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    frac = pos - low
    return float(ordered[low] * (1 - frac) + ordered[high] * frac)
