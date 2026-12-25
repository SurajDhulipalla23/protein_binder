"""The design engine: executes one round, charges the budget, logs everything.

Every arm runs through this engine, so the arms differ only in the
:class:`~protein_binder.types.RoundPlan` they ask for. That is deliberate: if
the fixed arm and the agent arm each had their own execution path, a difference
in the primary metric could come from the plumbing rather than from the policy,
and the experiment would measure nothing.

The engine is also the only place that charges the budget. A stage is clipped
to what the remaining budget can pay for and then stops; an arm never overspends
and never silently gets a free round.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .backends.base import Backends
from .budget import BudgetExhausted, BudgetLedger, CostModel
from .config import RunConfig
from .filters import FilterReport, ThresholdSet, apply_filters, summarise_scores
from .runstore import RunStore
from .types import (
    BackboneHandle,
    Decision,
    DesignRecord,
    RoundPlan,
    RoundSummary,
    Stage,
)


@dataclass
class DesignEngine:
    """Runs design rounds against a fixed budget and records them."""

    config: RunConfig
    store: RunStore
    backends: Backends
    ledger: BudgetLedger
    thresholds: ThresholdSet
    cost_model: CostModel

    designs: list[DesignRecord] = field(default_factory=list)
    backbones: dict[str, BackboneHandle] = field(default_factory=dict)
    rounds: list[RoundSummary] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)

    # -- budget helpers ------------------------------------------------------

    def estimate(self, stage: Stage, units: int) -> float:
        return self.cost_model.estimate(stage, units)

    def affordable_units(self, stage: Stage, units: int) -> int:
        """How many units of ``stage`` the remaining budget can pay for.

        Clipping here rather than letting a charge fail keeps a run's last round
        partial but valid: the designs that were paid for are real, and the
        ones that were not were never produced.
        """
        if units <= 0:
            return 0
        per_unit = self.cost_model.estimate(stage, 1)
        if per_unit <= 0:
            return units
        return max(0, min(units, int(self.ledger.remaining // per_unit)))

    def charge_stage(self, stage: Stage, units: int, *, round_index: int) -> float:
        """Charge a stage and return the seconds charged."""
        before = self.ledger.remaining
        if self.ledger.mode == "simulated":
            self.ledger.charge_estimate(stage, units, self.cost_model, round_index=round_index)
        else:  # pragma: no cover - requires real tools
            raise RuntimeError(
                "measured mode charges from the wall clock inside the stage call; "
                "charge it inside the stage call with BudgetLedger.measure()"
            )
        return before - self.ledger.remaining

    # -- logging -------------------------------------------------------------

    def log(
        self,
        *,
        round_index: int,
        tool: str,
        params: Mapping[str, Any],
        evidence: Mapping[str, Any],
        stated_reason: str,
        gpu_seconds: float,
    ) -> Decision:
        decision = Decision(
            round=round_index,
            tool=tool,
            params=params,
            evidence=evidence,
            stated_reason=stated_reason,
            gpu_seconds=gpu_seconds,
            budget_remaining_s=self.ledger.remaining,
        )
        self.decisions.append(decision)
        self.store.append_decision(decision)
        return decision

    # -- the round -----------------------------------------------------------

    def run_round(self, plan: RoundPlan, round_index: int) -> RoundSummary:
        """Diffuse, design, refold, score, filter. Returns what the policy reads.

        Stages run in order and each is clipped to the remaining budget, so a
        round that cannot afford to refold anything still records the backbones
        and sequences it paid for.
        """
        # The policy's own account of this round, written before any compute is
        # spent, so it can be checked afterwards against what the scores did.
        self.log(
            round_index=round_index,
            tool="adapt_parameters",
            params=plan.parameters(),
            evidence=plan.evidence,
            stated_reason=plan.stated_reason,
            gpu_seconds=0.0,
        )

        round_backbones = self._stage_diffuse(plan, round_index)
        new_designs = self._stage_design(plan, round_index, round_backbones)
        self._stage_predict(plan, round_index, new_designs)
        if plan.score_affinity:
            self._stage_affinity(plan, round_index, new_designs)
        report = self._stage_filter(plan, round_index, new_designs)

        self.store.append_designs(new_designs)
        self.store.write_sequences_fasta(new_designs)
        self.designs.extend(new_designs)

        summary = self._summarise_round(plan, round_index, new_designs, report, round_backbones)
        self.rounds.append(summary)
        self.store.append_round(summary)
        return summary

    def _stage_diffuse(self, plan: RoundPlan, round_index: int) -> list[BackboneHandle]:
        if plan.reuse_backbones:
            # Reusing existing backbones is the adaptive move that costs nothing
            # in diffusion: it is how an agent concentrates budget on a family
            # that already scores well, and the reason it can lose diversity.
            reused = [self.backbones[b] for b in plan.reuse_backbones if b in self.backbones]
            missing = [b for b in plan.reuse_backbones if b not in self.backbones]
            if missing:
                raise KeyError(f"round {round_index} asked to reuse unknown backbones: {missing}")
            self.log(
                round_index=round_index,
                tool="diffuse_backbones",
                params={"skipped": True, "reused_backbones": list(plan.reuse_backbones)},
                evidence=dict(plan.evidence),
                stated_reason=plan.stated_reason or "reusing existing backbones; no diffusion",
                gpu_seconds=0.0,
            )
            return reused

        wanted = plan.n_backbones
        affordable = self.affordable_units(Stage.DIFFUSE, wanted)
        if affordable == 0:
            self.log(
                round_index=round_index,
                tool="diffuse_backbones",
                params={"requested": wanted, "produced": 0},
                evidence={"budget_remaining_s": round(self.ledger.remaining, 1)},
                stated_reason="budget cannot pay for a single backbone",
                gpu_seconds=0.0,
            )
            return []

        handles = self.backends.diffusion.diffuse(
            target=self.config.target,
            hotspots=plan.hotspots,
            length_range=plan.length_range,
            count=affordable,
            round_index=round_index,
            out_dir=self.store.backbone_dir,
            id_prefix=f"r{round_index:02d}",
        )
        charged = self.charge_stage(Stage.DIFFUSE, len(handles), round_index=round_index)
        for handle in handles:
            self.backbones[handle.backbone_id] = handle
        self.log(
            round_index=round_index,
            tool="diffuse_backbones",
            params={
                "requested": wanted,
                "produced": len(handles),
                "hotspots": list(plan.hotspots),
                "length_range": list(plan.length_range),
            },
            evidence=dict(plan.evidence),
            stated_reason=plan.stated_reason,
            gpu_seconds=charged,
        )
        return handles

    def _stage_design(
        self, plan: RoundPlan, round_index: int, backbones: Sequence[BackboneHandle]
    ) -> list[DesignRecord]:
        produced: list[DesignRecord] = []
        for backbone in backbones:
            wanted = plan.seqs_per_backbone
            affordable = self.affordable_units(Stage.DESIGN, wanted)
            if affordable == 0:
                break
            sequences = self.backends.sequence.design(
                backbone=backbone,
                target=self.config.target,
                count=affordable,
                temperature=plan.temperature,
                id_prefix=f"r{round_index:02d}",
            )
            charged = self.charge_stage(Stage.DESIGN, len(sequences), round_index=round_index)
            best = min((s.mpnn_score for s in sequences), default=None)
            self.log(
                round_index=round_index,
                tool="design_sequences",
                params={
                    "backbone": backbone.backbone_id,
                    "n": len(sequences),
                    "temperature": plan.temperature,
                },
                evidence={**dict(plan.evidence), "best_mpnn_score": best},
                stated_reason=plan.stated_reason,
                gpu_seconds=charged,
            )
            produced.extend(
                DesignRecord(
                    design_id=sequence.design_id,
                    run_id=self.store.run_id,
                    round_index=round_index,
                    backbone_id=backbone.backbone_id,
                    sequence=sequence.sequence,
                    mpnn_score=sequence.mpnn_score,
                    family=backbone.family,
                )
                for sequence in sequences
            )
        return produced

    def _stage_predict(
        self, plan: RoundPlan, round_index: int, designs: Sequence[DesignRecord]
    ) -> None:
        affordable = self.affordable_units(Stage.PREDICT, len(designs))
        scored = 0
        for design in designs[:affordable]:
            backbone = self.backbones[design.backbone_id]
            from .types import SequenceResult

            design.scores = self.backends.folding.predict_complex(
                design=SequenceResult(
                    design_id=design.design_id,
                    backbone_id=design.backbone_id,
                    sequence=design.sequence,
                    mpnn_score=design.mpnn_score,
                ),
                backbone=backbone,
                target=self.config.target,
                out_path=self.store.prediction_path(design.design_id),
            )
            scored += 1
        charged = (
            self.charge_stage(Stage.PREDICT, scored, round_index=round_index) if scored else 0.0
        )
        best = min((d.scores.interface_pae for d in designs if d.scores is not None), default=None)
        self.log(
            round_index=round_index,
            tool="predict_complex",
            params={
                "n_requested": len(designs),
                "n_scored": scored,
                "model": self.config.backend.folding_model,
            },
            evidence={"best_interface_pae": best},
            stated_reason=(
                plan.stated_reason
                if scored == len(designs)
                else "budget ran out partway through refolding this round"
            ),
            gpu_seconds=charged,
        )

    def _stage_affinity(
        self, plan: RoundPlan, round_index: int, designs: Sequence[DesignRecord]
    ) -> None:
        from .types import SequenceResult

        candidates = [d for d in designs if d.scores is not None]
        affordable = self.affordable_units(Stage.AFFINITY, len(candidates))
        scored = 0
        for design in candidates[:affordable]:
            design.affinity = self.backends.affinity.score_affinity(
                design=SequenceResult(
                    design_id=design.design_id,
                    backbone_id=design.backbone_id,
                    sequence=design.sequence,
                    mpnn_score=design.mpnn_score,
                ),
                target=self.config.target,
            )
            scored += 1
        charged = (
            self.charge_stage(Stage.AFFINITY, scored, round_index=round_index) if scored else 0.0
        )
        self.log(
            round_index=round_index,
            tool="score_affinity",
            params={"n_requested": len(candidates), "n_scored": scored},
            evidence={},
            stated_reason=plan.stated_reason,
            gpu_seconds=charged,
        )

    def _stage_filter(
        self, plan: RoundPlan, round_index: int, designs: Sequence[DesignRecord]
    ) -> FilterReport:
        report = apply_filters(designs, self.thresholds)
        self.log(
            round_index=round_index,
            tool="apply_filters",
            params={"threshold_set": self.thresholds.name, "n_designs": len(designs)},
            evidence={
                "n_passed": report.n_passed,
                "pass_rate": round(report.pass_rate, 4),
                "sole_failure_counts": dict(report.sole_failure_counts),
            },
            stated_reason="scoring this round against the fixed threshold set",
            gpu_seconds=0.0,
        )
        return report

    def _summarise_round(
        self,
        plan: RoundPlan,
        round_index: int,
        designs: Sequence[DesignRecord],
        report: FilterReport,
        backbones: Sequence[BackboneHandle],
    ) -> RoundSummary:
        scored = [d for d in designs if d.scores is not None]
        ipae = [d.scores.interface_pae for d in scored]  # type: ignore[union-attr]
        plddt = [d.scores.plddt for d in scored]  # type: ignore[union-attr]
        best_by_backbone: dict[str, float] = {}
        for design in scored:
            current = best_by_backbone.get(design.backbone_id)
            value = design.scores.interface_pae  # type: ignore[union-attr]
            if current is None or value < current:
                best_by_backbone[design.backbone_id] = value

        passing_backbones = sorted(
            {d.backbone_id for d in designs if d.verdict is not None and d.verdict.passed}
        )
        return RoundSummary(
            round_index=round_index,
            plan=plan,
            n_designs=len(designs),
            n_passing=report.n_passed,
            gpu_seconds=self.ledger.spent_by_round.get(round_index, 0.0),
            best_interface_pae=min(ipae) if ipae else None,
            median_interface_pae=statistics.median(ipae) if ipae else None,
            best_plddt=max(plddt) if plddt else None,
            median_plddt=statistics.median(plddt) if plddt else None,
            per_filter_pass={k: v["passed"] for k, v in report.per_filter.items()},
            backbones=tuple(b.backbone_id for b in backbones),
            passing_backbones=tuple(passing_backbones),
            best_by_backbone=best_by_backbone,
        )

    # -- summary -------------------------------------------------------------

    def run_summary(self) -> dict[str, Any]:
        """What ``get_run_summary`` returns: distributions, spend, budget left."""
        report = apply_filters(self.designs, self.thresholds, annotate=False)
        return {
            "run_id": self.store.run_id,
            "threshold_set": self.thresholds.name,
            "thresholds_verified": self.thresholds.verified,
            "n_designs": len(self.designs),
            "n_rounds": len(self.rounds),
            "filters": report.to_dict(),
            "score_distributions": summarise_scores(self.designs),
            "budget": self.ledger.to_dict(),
            "rounds": [
                {
                    "round_index": r.round_index,
                    "n_designs": r.n_designs,
                    "n_passing": r.n_passing,
                    "pass_rate": round(r.pass_rate, 4),
                    "gpu_seconds": round(r.gpu_seconds, 1),
                    "best_interface_pae": r.best_interface_pae,
                    "median_interface_pae": r.median_interface_pae,
                    "best_plddt": r.best_plddt,
                    "stated_reason": r.plan.stated_reason,
                }
                for r in self.rounds
            ],
            "backend": dict(self.backends.provenance),
        }

    def can_continue(self, plan: RoundPlan) -> bool:
        """Whether a round of this shape can be paid for at all.

        A round that cannot refold even one design tells the policy nothing, so
        the arms stop rather than spend the remainder generating sequences that
        will never be scored. This is the behaviour the ``budget_misread``
        failure mode is defined against.
        """
        if self.ledger.exhausted:
            return False
        minimum = (
            self.cost_model.estimate(Stage.DIFFUSE, 0 if plan.reuse_backbones else 1)
            + self.cost_model.estimate(Stage.DESIGN, 1)
            + self.cost_model.estimate(Stage.PREDICT, 1)
        )
        return self.ledger.can_afford(minimum)


def make_ledger(config: RunConfig) -> BudgetLedger:
    return BudgetLedger(total_seconds=config.budget_seconds, mode=config.accounting_mode)


__all__ = ["BudgetExhausted", "DesignEngine", "make_ledger"]
