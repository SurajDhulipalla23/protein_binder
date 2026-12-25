"""The results table.

Primary metric: filter-passing designs per GPU-hour, with the fixed pipeline
normalised to 1.0. Secondary: the number of distinct backbone clusters the
passing designs come from, and the fraction of budget spent on rounds that
produced no passing design.

Spread is reported for everything, never the mean alone. A single run of a
stochastic pipeline says little, and an arm that wins on the mean of three
seeds while overlapping the baseline's range has not been shown to win.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..runstore import RunStore, iter_runs

BASELINE_ARM = "fixed"


@dataclass(frozen=True)
class RunMetrics:
    run_id: str
    arm: str
    seed: int
    policy: str
    n_passing: int
    gpu_seconds: float
    passing_per_gpu_hour: float
    diversity_clusters: int
    largest_cluster_share: float
    wasted_budget_fraction: float
    n_designs: int
    n_rounds: int
    accounting_mode: str
    backend_kind: str
    folding_model: str
    thresholds_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "arm": self.arm,
            "seed": self.seed,
            "policy": self.policy,
            "n_passing": self.n_passing,
            "gpu_seconds": self.gpu_seconds,
            "passing_per_gpu_hour": self.passing_per_gpu_hour,
            "diversity_clusters": self.diversity_clusters,
            "largest_cluster_share": self.largest_cluster_share,
            "wasted_budget_fraction": self.wasted_budget_fraction,
            "n_designs": self.n_designs,
            "n_rounds": self.n_rounds,
            "accounting_mode": self.accounting_mode,
            "backend_kind": self.backend_kind,
            "folding_model": self.folding_model,
            "thresholds_verified": self.thresholds_verified,
        }


@dataclass(frozen=True)
class Spread:
    """Mean and range over seeds. ``n`` is the number of runs behind it."""

    mean: float
    sd: float
    low: float
    high: float
    n: int
    values: tuple[float, ...]

    @classmethod
    def of(cls, values: Sequence[float]) -> Spread:
        if not values:
            return cls(0.0, 0.0, 0.0, 0.0, 0, ())
        return cls(
            mean=statistics.fmean(values),
            sd=statistics.stdev(values) if len(values) > 1 else 0.0,
            low=min(values),
            high=max(values),
            n=len(values),
            values=tuple(values),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": round(self.mean, 4),
            "sd": round(self.sd, 4),
            "low": round(self.low, 4),
            "high": round(self.high, 4),
            "n": self.n,
            "values": [round(v, 4) for v in self.values],
        }

    def overlaps(self, other: Spread) -> bool:
        if self.n == 0 or other.n == 0:
            return True
        return self.low <= other.high and other.low <= self.high


@dataclass(frozen=True)
class ArmSummary:
    arm: str
    runs: tuple[RunMetrics, ...]
    passing_per_gpu_hour: Spread
    n_passing: Spread
    diversity_clusters: Spread
    wasted_budget_fraction: Spread
    largest_cluster_share: Spread

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "n_runs": len(self.runs),
            "seeds": sorted({r.seed for r in self.runs}),
            "passing_per_gpu_hour": self.passing_per_gpu_hour.to_dict(),
            "n_passing": self.n_passing.to_dict(),
            "diversity_clusters": self.diversity_clusters.to_dict(),
            "wasted_budget_fraction": self.wasted_budget_fraction.to_dict(),
            "largest_cluster_share": self.largest_cluster_share.to_dict(),
        }


@dataclass(frozen=True)
class ResultsTable:
    arms: tuple[ArmSummary, ...]
    baseline: str
    warnings: tuple[str, ...]

    def arm(self, name: str) -> ArmSummary | None:
        return next((a for a in self.arms if a.arm == name), None)

    def normalised(self, name: str) -> float | None:
        """Primary metric relative to the baseline arm."""
        baseline = self.arm(self.baseline)
        target = self.arm(name)
        if baseline is None or target is None or baseline.passing_per_gpu_hour.mean == 0:
            return None
        return target.passing_per_gpu_hour.mean / baseline.passing_per_gpu_hour.mean

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline,
            "arms": [a.to_dict() for a in self.arms],
            "normalised_passing_per_gpu_hour": {
                a.arm: (round(v, 4) if (v := self.normalised(a.arm)) is not None else None)
                for a in self.arms
            },
            "warnings": list(self.warnings),
        }


def load_run_metrics(store: RunStore) -> RunMetrics | None:
    """Read one run's report. Returns ``None`` for a run that never finished."""
    report = store.read_report()
    if not report:
        return None
    manifest = store.read_manifest()
    metrics = report.get("metrics", {})
    backend = report.get("backend", {})
    return RunMetrics(
        run_id=store.run_id,
        arm=str(report.get("arm", manifest.get("arm", "unknown"))),
        seed=int(report.get("seed", manifest.get("seed", -1))),
        policy=str(report.get("policy", manifest.get("policy", "unknown"))),
        n_passing=int(metrics.get("n_passing", 0)),
        gpu_seconds=float(metrics.get("gpu_seconds", 0.0)),
        passing_per_gpu_hour=float(metrics.get("passing_per_gpu_hour", 0.0)),
        diversity_clusters=int(metrics.get("diversity_clusters", 0)),
        largest_cluster_share=float(metrics.get("largest_cluster_share", 0.0)),
        wasted_budget_fraction=float(metrics.get("wasted_budget_fraction", 0.0)),
        n_designs=int(report.get("n_designs", 0)),
        n_rounds=int(report.get("n_rounds", 0)),
        accounting_mode=str(manifest.get("accounting_mode", "unknown")),
        backend_kind=str(backend.get("kind", "unknown")),
        folding_model=str(backend.get("folding_model", "unknown")),
        thresholds_verified=bool(report.get("thresholds_verified", False)),
    )


def build_results(
    runs: Iterable[RunStore] | str | Path, *, baseline: str = BASELINE_ARM
) -> ResultsTable:
    """Aggregate finished runs into the results table.

    Refuses to pool runs that are not comparable. SPEC.md requires one
    refolding model's verdicts to be primary and the other's to be a
    cross-check, never mixed, and a simulated run's budget is not the same
    quantity as a measured one — so both of those produce warnings loud enough
    to appear in the table itself rather than a silently averaged number.
    """
    stores = list(iter_runs(runs)) if isinstance(runs, (str, Path)) else list(runs)
    metrics = [m for m in (load_run_metrics(s) for s in stores) if m is not None]

    warnings: list[str] = []
    if not metrics:
        return ResultsTable(arms=(), baseline=baseline, warnings=("no finished runs found",))

    modes = {m.accounting_mode for m in metrics}
    if len(modes) > 1:
        warnings.append(
            f"runs mix budget accounting modes {sorted(modes)}; GPU-hour figures are not "
            "comparable across them and must not be pooled"
        )
    models = {m.folding_model for m in metrics}
    if len(models) > 1:
        warnings.append(
            f"runs mix refolding models {sorted(models)}; report one as primary and the other "
            "as a cross-check rather than averaging them"
        )
    kinds = {m.backend_kind for m in metrics}
    if "simulated" in kinds:
        warnings.append(
            "at least one run used the simulated backend: its scores are generated, not "
            "predicted, and must not be reported as results"
        )
    if not all(m.thresholds_verified for m in metrics):
        warnings.append(
            "thresholds are not marked verified against the primary text; confirm them "
            "before publishing (see docs/thresholds.md)"
        )
    seeds_per_arm = {}
    for metric in metrics:
        seeds_per_arm.setdefault(metric.arm, set()).add(metric.seed)
    thin = sorted(arm for arm, seeds in seeds_per_arm.items() if len(seeds) < 3)
    if thin:
        warnings.append(
            f"fewer than three seeds for {thin}; SPEC.md sets three per arm as the minimum "
            "because a single run of a stochastic pipeline says little"
        )

    by_arm: dict[str, list[RunMetrics]] = {}
    for metric in metrics:
        by_arm.setdefault(metric.arm, []).append(metric)

    order = [baseline, "agent", "random"]
    arms: list[ArmSummary] = []
    for arm in sorted(by_arm, key=lambda a: (order.index(a) if a in order else len(order), a)):
        runs_for_arm = sorted(by_arm[arm], key=lambda m: m.seed)
        arms.append(
            ArmSummary(
                arm=arm,
                runs=tuple(runs_for_arm),
                passing_per_gpu_hour=Spread.of([m.passing_per_gpu_hour for m in runs_for_arm]),
                n_passing=Spread.of([float(m.n_passing) for m in runs_for_arm]),
                diversity_clusters=Spread.of([float(m.diversity_clusters) for m in runs_for_arm]),
                wasted_budget_fraction=Spread.of([m.wasted_budget_fraction for m in runs_for_arm]),
                largest_cluster_share=Spread.of([m.largest_cluster_share for m in runs_for_arm]),
            )
        )
    return ResultsTable(arms=tuple(arms), baseline=baseline, warnings=tuple(warnings))


def format_results_markdown(table: ResultsTable) -> str:
    """The results table as it goes into the README."""
    if not table.arms:
        return "# Results\n\nNo finished runs found.\n"

    lines = [
        "# Results",
        "",
        f"Primary metric: filter-passing designs per GPU-hour, `{table.baseline}` normalised "
        "to 1.0. Every figure is mean over seeds with the range across seeds in brackets.",
        "",
        "| Arm | Passing / GPU-hour | vs baseline | Passing designs | Backbone clusters | "
        "Wasted budget | Seeds |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    baseline_arm = table.arm(table.baseline)
    for summary in table.arms:
        normalised = table.normalised(summary.arm)
        marker = ""
        if (
            baseline_arm is not None
            and summary.arm != table.baseline
            and summary.passing_per_gpu_hour.overlaps(baseline_arm.passing_per_gpu_hour)
        ):
            # An arm whose range overlaps the baseline's has not been shown to
            # differ from it, whatever the means say.
            marker = " ⚠︎"
        lines.append(
            (
                "| `{arm}` | {ph} | {norm}{marker} | {passes} | {clusters} | {wasted} | {seeds} |"
            ).format(
                arm=summary.arm,
                ph=_spread(summary.passing_per_gpu_hour),
                norm=f"{normalised:.2f}x" if normalised is not None else "—",
                marker=marker,
                passes=_spread(summary.n_passing, decimals=0),
                clusters=_spread(summary.diversity_clusters, decimals=1),
                wasted=_spread(summary.wasted_budget_fraction, decimals=2),
                seeds=summary.passing_per_gpu_hour.n,
            )
        )

    lines += [
        "",
        "⚠︎ marks an arm whose across-seed range overlaps the baseline's: the difference in "
        "means is not separated from seed noise.",
        "",
    ]
    if table.warnings:
        lines += ["## Warnings", ""]
        lines += [f"- {w}" for w in table.warnings]
        lines.append("")
    return "\n".join(lines)


def _spread(spread: Spread, *, decimals: int = 2) -> str:
    if spread.n == 0:
        return "—"
    if spread.n == 1:
        return f"{spread.mean:.{decimals}f}"
    return f"{spread.mean:.{decimals}f} [{spread.low:.{decimals}f}–{spread.high:.{decimals}f}]"


def per_run_markdown(table: ResultsTable) -> str:
    """Every run listed individually, so no seed hides inside a mean."""
    lines = [
        "| Run | Arm | Seed | Passing | GPU-s | Passing/GPU-h | Clusters | Rounds |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for summary in table.arms:
        for run in summary.runs:
            lines.append(
                f"| `{run.run_id}` | {run.arm} | {run.seed} | {run.n_passing} | "
                f"{run.gpu_seconds:.0f} | {run.passing_per_gpu_hour:.2f} | "
                f"{run.diversity_clusters} | {run.n_rounds} |"
            )
    return "\n".join(lines)


def collect_warnings(table: ResultsTable) -> Mapping[str, Any]:
    return {"warnings": list(table.warnings)}
