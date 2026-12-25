"""The GPU-second budget.

SPEC.md fixes a per-arm budget up front and requires it to be enforced, not
merely reported, so this ledger is the only thing allowed to decide whether a
stage runs. Two accounting modes exist and a run records which it used:

``measured``
    Wall-clock seconds of the subprocess, for real GPU runs.
``simulated``
    Seconds predicted by a per-stage cost model, for the simulated backend.

Mixing the two inside one comparison would make the primary metric meaningless,
so :class:`BudgetLedger` refuses to charge in a mode other than its own.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from .types import Stage


class BudgetExhausted(RuntimeError):
    """Raised when a charge would take a run past its budget."""


@dataclass(frozen=True)
class CostModel:
    """Per-unit GPU-second costs used by the simulated accounting mode.

    Defaults are order-of-magnitude figures for a single consumer GPU and are
    *assumptions*, not measurements: they exist so the simulated arms spend a
    plausible budget shape (dominated by diffusion and refolding, per SPEC.md).
    Replace them with measured per-stage timings before quoting any
    GPU-hour number from a simulated run.
    """

    seconds_per_backbone: float = 55.0
    seconds_per_sequence: float = 1.5
    seconds_per_fold: float = 32.0
    seconds_per_affinity: float = 18.0
    measured: bool = False
    """Accounting mode: charge the budget from the wall clock, not this model.

    Distinct from :attr:`calibrated`. ``measured`` is about *how a run charges
    the ledger*; ``calibrated`` is about *where the numbers below came from*.
    A subprocess run sets ``measured: true`` and still has uncalibrated figures
    until someone times a round, which is exactly the state that produced the
    line "Cost model: measured - assumed order-of-magnitude figures".
    """
    calibrated: bool = False
    """True only once these per-unit figures come from a timed run."""
    source: str = "assumed order-of-magnitude figures, not measured"

    def estimate(self, stage: Stage, units: int) -> float:
        per_unit = {
            Stage.DIFFUSE: self.seconds_per_backbone,
            Stage.DESIGN: self.seconds_per_sequence,
            Stage.PREDICT: self.seconds_per_fold,
            Stage.AFFINITY: self.seconds_per_affinity,
        }[stage]
        return per_unit * units

    def to_dict(self) -> dict[str, Any]:
        return {
            "seconds_per_backbone": self.seconds_per_backbone,
            "seconds_per_sequence": self.seconds_per_sequence,
            "seconds_per_fold": self.seconds_per_fold,
            "seconds_per_affinity": self.seconds_per_affinity,
            "measured": self.measured,
            "calibrated": self.calibrated,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CostModel:
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


@dataclass
class BudgetLedger:
    """Tracks GPU-seconds spent against a fixed cap.

    The cap is hard: :meth:`charge` raises rather than silently overspending,
    and :meth:`can_afford` is how an arm asks whether to start a stage at all.
    Over-budget is a bug in an arm, not a tolerable rounding error, because
    every arm is compared at the same budget.
    """

    total_seconds: float
    mode: str = "simulated"
    spent_by_stage: dict[str, float] = field(default_factory=dict)
    spent_by_round: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.total_seconds <= 0:
            raise ValueError("total_seconds must be positive")
        if self.mode not in {"simulated", "measured"}:
            raise ValueError("mode must be 'simulated' or 'measured'")

    @property
    def spent(self) -> float:
        return sum(self.spent_by_stage.values())

    @property
    def remaining(self) -> float:
        return self.total_seconds - self.spent

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0

    def can_afford(self, seconds: float) -> bool:
        return seconds <= self.remaining + 1e-9

    def charge(self, stage: Stage, seconds: float, *, round_index: int | None = None) -> float:
        """Record spend, refusing to exceed the cap.

        Returns the remaining budget. Raises :class:`BudgetExhausted` if the
        charge does not fit, having recorded nothing.
        """
        if seconds < 0:
            raise ValueError("cannot charge negative seconds")
        if not self.can_afford(seconds):
            raise BudgetExhausted(
                f"charging {seconds:.1f}s to {stage.value} would exceed the budget: "
                f"{self.remaining:.1f}s remain of {self.total_seconds:.1f}s"
            )
        self.spent_by_stage[stage.value] = self.spent_by_stage.get(stage.value, 0.0) + seconds
        if round_index is not None:
            self.spent_by_round[round_index] = self.spent_by_round.get(round_index, 0.0) + seconds
        return self.remaining

    @contextmanager
    def measure(self, stage: Stage, *, round_index: int | None = None) -> Iterator[None]:
        """Charge the wall-clock duration of a block. Only in ``measured`` mode."""
        if self.mode != "measured":
            raise RuntimeError(
                "wall-clock measurement is only valid in 'measured' mode; this ledger "
                f"is in {self.mode!r} mode and must be charged from the cost model"
            )
        start = time.perf_counter()
        try:
            yield
        finally:
            self.charge(stage, time.perf_counter() - start, round_index=round_index)

    def charge_estimate(
        self,
        stage: Stage,
        units: int,
        cost_model: CostModel,
        *,
        round_index: int | None = None,
    ) -> float:
        """Charge a cost-model estimate. Only in ``simulated`` mode."""
        if self.mode != "simulated":
            raise RuntimeError(
                "cost-model charging is only valid in 'simulated' mode; this ledger "
                f"is in {self.mode!r} mode and must be charged from wall clock"
            )
        return self.charge(stage, cost_model.estimate(stage, units), round_index=round_index)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_seconds": self.total_seconds,
            "mode": self.mode,
            "spent_seconds": round(self.spent, 3),
            "remaining_seconds": round(self.remaining, 3),
            "spent_by_stage": {k: round(v, 3) for k, v in self.spent_by_stage.items()},
            "spent_by_round": {str(k): round(v, 3) for k, v in self.spent_by_round.items()},
        }


def wasted_fraction(
    spent_by_round: Mapping[int, float], passing_by_round: Mapping[int, int]
) -> float:
    """Fraction of budget spent on rounds that produced no passing design.

    One of the two secondary metrics in SPEC.md. Rounds with no recorded spend
    contribute nothing either way.
    """
    total = sum(spent_by_round.values())
    if total <= 0:
        return 0.0
    wasted = sum(
        seconds
        for round_index, seconds in spent_by_round.items()
        if passing_by_round.get(round_index, 0) == 0
    )
    return wasted / total
