"""Budget arithmetic before any GPU time is spent.

The point of this module is to make one number visible: how many rounds the
budget actually buys at the configured round size. An agent arm that can afford
two rounds cannot adapt — it makes one decision and stops — so the comparison
against the fixed arm would be measuring almost nothing, and that is much
cheaper to discover here than after 54 GPU-hours.

Everything here is arithmetic over the config's cost model. If the cost model is
estimated, so is every number below, and the report says so.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import RunConfig
from .types import Stage

# Below this, an "adaptive" arm barely gets to adapt: with three rounds it sees
# two sets of scores and makes two decisions. Not a statistical threshold, just
# the point past which calling the arm adaptive starts to overstate it.
MIN_USEFUL_ROUNDS = 4


@dataclass(frozen=True)
class RoundCost:
    """What one round costs, by stage, under the config's cost model."""

    backbones: int
    sequences: int
    predictions: int
    affinities: int
    diffuse_seconds: float
    design_seconds: float
    predict_seconds: float
    affinity_seconds: float

    @property
    def total_seconds(self) -> float:
        return (
            self.diffuse_seconds
            + self.design_seconds
            + self.predict_seconds
            + self.affinity_seconds
        )

    @property
    def dominant_stage(self) -> str:
        stages = {
            "diffuse": self.diffuse_seconds,
            "design": self.design_seconds,
            "predict": self.predict_seconds,
            "affinity": self.affinity_seconds,
        }
        return max(stages, key=lambda name: stages[name])

    def to_dict(self) -> dict[str, Any]:
        return {
            "backbones": self.backbones,
            "sequences": self.sequences,
            "predictions": self.predictions,
            "affinities": self.affinities,
            "diffuse_seconds": self.diffuse_seconds,
            "design_seconds": self.design_seconds,
            "predict_seconds": self.predict_seconds,
            "affinity_seconds": self.affinity_seconds,
            "total_seconds": self.total_seconds,
            "dominant_stage": self.dominant_stage,
        }


@dataclass(frozen=True)
class Preflight:
    config_name: str
    round_cost: RoundCost
    budget_seconds: float
    affordable_rounds: float
    max_rounds: int
    designs_per_round: int
    designs_in_budget: int
    cost_model_calibrated: bool
    cost_model_source: str
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_name": self.config_name,
            "round_cost": self.round_cost.to_dict(),
            "budget_seconds": self.budget_seconds,
            "affordable_rounds": self.affordable_rounds,
            "max_rounds": self.max_rounds,
            "designs_per_round": self.designs_per_round,
            "designs_in_budget": self.designs_in_budget,
            "cost_model_calibrated": self.cost_model_calibrated,
            "cost_model_source": self.cost_model_source,
            "warnings": list(self.warnings),
        }


def round_cost(config: RunConfig) -> RoundCost:
    """Cost of one round at the configured defaults."""
    defaults = config.round_defaults
    backbones = defaults.n_backbones
    sequences = backbones * defaults.seqs_per_backbone
    predictions = sequences
    affinities = sequences if defaults.score_affinity else 0
    model = config.cost_model
    return RoundCost(
        backbones=backbones,
        sequences=sequences,
        predictions=predictions,
        affinities=affinities,
        diffuse_seconds=model.estimate(Stage.DIFFUSE, backbones),
        design_seconds=model.estimate(Stage.DESIGN, sequences),
        predict_seconds=model.estimate(Stage.PREDICT, predictions),
        affinity_seconds=model.estimate(Stage.AFFINITY, affinities),
    )


def preflight(config: RunConfig, *, expected_pass_rate: float = 0.066) -> Preflight:
    """Check a config's budget against its round size before anything is spent.

    ``expected_pass_rate`` defaults to the ~6.6% figure the simulated backend is
    tuned towards, and is used only to say whether a round is large enough to
    expect a single passing design. It is a published order of magnitude for a
    different target and is not a prediction for this one.
    """
    cost = round_cost(config)
    budget = config.budget_seconds
    affordable = budget / cost.total_seconds if cost.total_seconds > 0 else float("inf")
    designs_per_round = cost.predictions
    designs_in_budget = int(designs_per_round * affordable)

    warnings: list[str] = []
    if not config.cost_model.calibrated:
        warnings.append(
            f"The cost model is not calibrated ({config.cost_model.source}), so every number "
            "here is an estimate. Time one round and set cost_model.calibrated before "
            "trusting the round count. Note that cost_model.measured is a different claim: "
            "it says the run charges the ledger from the wall clock, not that these per-unit "
            "figures were measured."
        )
    if affordable < MIN_USEFUL_ROUNDS:
        warnings.append(
            f"The budget affords {affordable:.1f} rounds at this round size. An agent arm "
            f"needs more than {MIN_USEFUL_ROUNDS} to adapt over: below that it makes one or "
            "two decisions and the comparison against the fixed arm measures almost nothing. "
            "Reduce the round size, raise the budget, or make the refold cheaper."
        )
    if affordable > config.agent.max_rounds:
        warnings.append(
            f"The budget affords {affordable:.1f} rounds but agent.max_rounds is "
            f"{config.agent.max_rounds}, so the arms stop on the round cap rather than on "
            "the budget. The budget is then not the binding constraint and the arms are no "
            "longer matched on compute — raise max_rounds or lower the budget."
        )
    # The power question, and the one most worth refusing a run over: how many
    # passing designs the whole budget is expected to yield. The simulated demo
    # saw the fixed arm score 19, 0 and 8 on three seeds of one configuration,
    # so an arm difference smaller than that spread cannot be read as a result.
    expected_total = designs_in_budget * expected_pass_rate
    if expected_total < 20:
        warnings.append(
            f"The whole budget is expected to yield about {expected_total:.0f} passing "
            f"designs per arm ({designs_in_budget} designs at {expected_pass_rate:.1%}). "
            "Seed-to-seed spread on a single configuration is already of that size, so an "
            "arm difference this run could show would not be separable from noise. Treat a "
            "run at this size as a plumbing test, not as the experiment."
        )

    expected_passes = designs_per_round * expected_pass_rate
    if expected_passes < 1.0:
        warnings.append(
            f"At {designs_per_round} designs per round and a {expected_pass_rate:.1%} pass "
            f"rate, a round yields {expected_passes:.2f} passing designs on average. The "
            "agent is then adapting on rounds that mostly contain no passes, which is a "
            "weak signal to steer on and shows up as premature_abandonment findings."
        )
    if cost.dominant_stage == "predict" and cost.predict_seconds > 0.8 * cost.total_seconds:
        share = cost.predict_seconds / cost.total_seconds
        warnings.append(
            f"Refolding is {share:.0%} of the round. Cropping the target to the hotspot "
            "neighbourhood is the usual way to buy rounds back; see docs/target.md for what "
            "that costs in fidelity."
        )
    return Preflight(
        config_name=config.target.name,
        round_cost=cost,
        budget_seconds=budget,
        affordable_rounds=affordable,
        max_rounds=config.agent.max_rounds,
        designs_per_round=designs_per_round,
        designs_in_budget=designs_in_budget,
        cost_model_calibrated=config.cost_model.calibrated,
        cost_model_source=config.cost_model.source,
        warnings=tuple(warnings),
    )


def format_preflight(report: Preflight) -> str:
    """The human-readable pre-flight, printed by ``pbd preflight``."""
    cost = report.round_cost
    hours = report.budget_seconds / 3600.0
    lines = [
        f"# Pre-flight: {report.config_name}",
        "",
        f"Budget {report.budget_seconds:,.0f} GPU-s ({hours:.1f} GPU-h) per arm.",
        "",
        "| Stage | Units | GPU-s | Share |",
        "| --- | --- | --- | --- |",
    ]
    rows = (
        ("diffuse", cost.backbones, cost.diffuse_seconds),
        ("design", cost.sequences, cost.design_seconds),
        ("predict", cost.predictions, cost.predict_seconds),
        ("affinity", cost.affinities, cost.affinity_seconds),
    )
    for name, units, seconds in rows:
        share = seconds / cost.total_seconds if cost.total_seconds else 0.0
        lines.append(f"| `{name}` | {units} | {seconds:,.0f} | {share:.0%} |")
    lines += [
        f"| **round** | {cost.predictions} designs | **{cost.total_seconds:,.0f}** | 100% |",
        "",
        f"- Rounds the budget affords: **{report.affordable_rounds:.1f}** "
        f"(agent.max_rounds = {report.max_rounds})",
        f"- Designs per round: {report.designs_per_round}",
        f"- Designs in the whole budget: ~{report.designs_in_budget}",
        f"- Cost model: {'calibrated' if report.cost_model_calibrated else 'ESTIMATED'} "
        f"— {report.cost_model_source}",
    ]
    if report.warnings:
        lines += ["", "## Warnings", ""]
        lines += [f"- {warning}" for warning in report.warnings]
    else:
        lines += ["", "No warnings."]
    return "\n".join(lines) + "\n"
