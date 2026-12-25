"""Running one arm end to end.

An arm is: build the engine, ask the policy for a plan, run the round, repeat
until the budget cannot fund another round. Nothing arm-specific happens here —
that is the point. The run ends by writing a report that the analysis reads,
and the report records the budget mode and backend provenance so a simulated
run can never be mistaken for a measured one.
"""

from __future__ import annotations

import platform
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import __version__
from ..backends import build_backends
from ..budget import wasted_fraction
from ..config import RunConfig, manifest_config
from ..diversity import cluster_passing_designs
from ..engine import DesignEngine, make_ledger
from ..filters import apply_filters
from ..runstore import RunStore, new_run_id
from ..types import DesignRecord
from .policies import Policy, PolicyState, build_policy


@dataclass
class ArmResult:
    """What one run of one arm produced."""

    run_id: str
    arm: str
    seed: int
    store: RunStore
    designs: list[DesignRecord]
    report: Mapping[str, Any]

    @property
    def n_passing(self) -> int:
        return int(self.report["filters"]["n_passed"])

    @property
    def gpu_seconds(self) -> float:
        return float(self.report["budget"]["spent_seconds"])

    @property
    def passes_per_gpu_hour(self) -> float:
        hours = self.gpu_seconds / 3600.0
        return self.n_passing / hours if hours > 0 else 0.0


def run_arm(
    config: RunConfig,
    *,
    arm: str,
    seed: int,
    base_dir: str | Path | None = None,
    policy: Policy | None = None,
    progress: bool = False,
) -> ArmResult:
    """Run one arm at one seed, to the budget.

    ``policy`` is injectable so a test or an ablation can supply its own
    without going through the arm-name lookup.
    """
    runs_dir = Path(base_dir or config.runs_dir)
    run_id = new_run_id(arm, seed)
    store = RunStore.create(runs_dir, run_id)
    backends = build_backends(config, seed=seed)
    ledger = make_ledger(config)
    thresholds = config.thresholds()
    engine = DesignEngine(
        config=config,
        store=store,
        backends=backends,
        ledger=ledger,
        thresholds=thresholds,
        cost_model=config.cost_model,
    )
    policy = policy or build_policy(arm, config, seed=seed)

    started = time.time()
    store.write_manifest(
        {
            "run_id": run_id,
            "arm": arm,
            "policy": policy.name,
            "seed": seed,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
            "config": manifest_config(config),
            "thresholds": thresholds.to_dict(),
            "backend": dict(backends.provenance),
            "accounting_mode": ledger.mode,
            "environment": {
                "package_version": __version__,
                "python": sys.version.split()[0],
                "platform": platform.platform(),
            },
        }
    )

    round_index = 0
    filter_breakdown: dict[str, int] = {}
    while True:
        state = PolicyState(
            round_index=round_index,
            rounds=list(engine.rounds),
            budget_total_s=ledger.total_seconds,
            budget_remaining_s=ledger.remaining,
            config=config,
            thresholds=thresholds,
            filter_breakdown=filter_breakdown,
        )
        plan = policy.next_plan(state)
        if plan is None:
            break
        if not engine.can_continue(plan):
            engine.log(
                round_index=round_index,
                tool="get_run_summary",
                params={"decision": "stop"},
                evidence={
                    "budget_remaining_s": round(ledger.remaining, 1),
                    "n_passing_so_far": sum(r.n_passing for r in engine.rounds),
                },
                stated_reason=(
                    "remaining budget cannot fund a round that reaches the scoring stage; "
                    "stopping rather than spending it on designs that will never be scored"
                ),
                gpu_seconds=0.0,
            )
            break

        summary = engine.run_round(plan, round_index)
        report = apply_filters(
            [d for d in engine.designs if d.round_index == round_index],
            thresholds,
            annotate=False,
        )
        filter_breakdown = dict(report.sole_failure_counts)
        if progress:
            print(
                f"[{arm} s{seed}] round {round_index}: {summary.n_passing}/{summary.n_designs} "
                f"passed, {ledger.remaining:.0f}s left — {plan.stated_reason}",
                flush=True,
            )
        round_index += 1

    report = _build_report(engine, arm=arm, seed=seed, policy_name=policy.name, started=started)
    store.write_report(report)
    return ArmResult(
        run_id=run_id,
        arm=arm,
        seed=seed,
        store=store,
        designs=engine.designs,
        report=report,
    )


def _build_report(
    engine: DesignEngine, *, arm: str, seed: int, policy_name: str, started: float
) -> dict[str, Any]:
    summary = engine.run_summary()
    passing_by_round = {r.round_index: r.n_passing for r in engine.rounds}
    diversity = cluster_passing_designs(
        engine.designs,
        {bid: handle.path for bid, handle in engine.backbones.items()},
        cutoff=engine.config.diversity_rmsd_cutoff,
    )
    gpu_seconds = engine.ledger.spent
    n_passing = int(summary["filters"]["n_passed"])
    return {
        **summary,
        "arm": arm,
        "seed": seed,
        "policy": policy_name,
        "wall_seconds": round(time.time() - started, 2),
        "metrics": {
            # The primary metric. Normalisation against the fixed arm happens in
            # the analysis, where every arm's figure is available at once.
            "passing_per_gpu_hour": round(n_passing / (gpu_seconds / 3600.0), 4)
            if gpu_seconds > 0
            else 0.0,
            "n_passing": n_passing,
            "gpu_seconds": round(gpu_seconds, 1),
            "diversity_clusters": diversity.n_clusters,
            "largest_cluster_share": round(diversity.largest_cluster_share, 4),
            "wasted_budget_fraction": round(
                wasted_fraction(engine.ledger.spent_by_round, passing_by_round), 4
            ),
        },
        "diversity": diversity.to_dict(),
        "n_decisions": len(engine.decisions),
    }
