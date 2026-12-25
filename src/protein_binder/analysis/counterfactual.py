"""Confirming a `premature_abandonment` candidate by re-running the backbone.

The taxonomy can only show that a backbone within reach of the threshold was
dropped while the run continued. Whether it *would* have passed is a
counterfactual, and the only way to settle it is to spend the compute the
original run did not: take the abandoned backbone, design more sequences on it,
refold them, and see.

This spends budget that was never part of the arm's allocation, so it is
recorded in its own run directory and must never be folded back into the
primary metric. It answers "was this candidate a real failure?", not "how well
did the arm do".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..backends import build_backends
from ..budget import BudgetLedger
from ..config import RunConfig, build_config, manifest_config
from ..engine import DesignEngine
from ..filters import ThresholdSet, apply_filters, get_threshold_set
from ..runstore import RunStore
from ..types import BackboneHandle, DesignRecord, SequenceResult, Stage


@dataclass(frozen=True)
class CounterfactualResult:
    run_id: str
    backbone_id: str
    n_designs: int
    n_passing: int
    best_interface_pae: float | None
    gpu_seconds: float
    original_best_interface_pae: float | None
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "backbone_id": self.backbone_id,
            "n_designs": self.n_designs,
            "n_passing": self.n_passing,
            "best_interface_pae": self.best_interface_pae,
            "gpu_seconds": round(self.gpu_seconds, 1),
            "original_best_interface_pae": self.original_best_interface_pae,
            "verdict": self.verdict,
            "note": (
                "Compute spent outside the arm's budget. Do not include in the primary "
                "metric; this only settles whether the abandonment candidate was real."
            ),
        }


def rerun_backbone(
    store: RunStore,
    backbone_id: str,
    *,
    count: int = 32,
    temperature: float | None = None,
    out_dir: str | Path | None = None,
) -> CounterfactualResult:
    """Design and score ``count`` more sequences for one backbone of a finished run.

    The backend is rebuilt from the original run's manifest, including its seed,
    so a simulated run reproduces the same latent backbone exactly and a real
    run uses the same tools and settings.
    """
    manifest = store.read_manifest()
    if not manifest:
        raise FileNotFoundError(f"run {store.run_id} has no manifest")
    config = _config_from_manifest(manifest)
    seed = int(manifest.get("seed", 0))
    thresholds = _thresholds_from_manifest(manifest, config)

    backbone_path = store.backbone_path(backbone_id)
    if not backbone_path.exists():
        raise FileNotFoundError(
            f"backbone {backbone_id} has no structure at {backbone_path}; the counterfactual "
            "cannot be run without it"
        )
    original = _original_best(store, backbone_id)

    from ..structure import read_pdb

    length = len(read_pdb(backbone_path).ca_coords())
    handle = BackboneHandle(
        backbone_id=backbone_id,
        path=str(backbone_path),
        length=length,
        round_index=0,
        family=None,
    )

    base = Path(out_dir) if out_dir else store.root.parent / "counterfactuals"
    target_store = RunStore.create(base, f"{store.run_id}--{backbone_id}")
    backends = build_backends(config, seed=seed)
    # Its own ledger, sized to exactly this check, so the original run's budget
    # is untouched and the extra spend is visible in the report.
    cost = config.cost_model.estimate(Stage.DESIGN, count) + config.cost_model.estimate(
        Stage.PREDICT, count
    )
    engine = DesignEngine(
        config=config,
        store=target_store,
        backends=backends,
        ledger=BudgetLedger(total_seconds=cost, mode=config.accounting_mode),
        thresholds=thresholds,
        cost_model=config.cost_model,
    )
    engine.backbones[backbone_id] = handle
    target_store.write_manifest(
        {
            "run_id": target_store.run_id,
            "arm": "counterfactual",
            "policy": f"rerun-backbone:{backbone_id}",
            "seed": seed,
            "derived_from": store.run_id,
            "config": manifest_config(config),
            "thresholds": thresholds.to_dict(),
            "backend": dict(backends.provenance),
            "accounting_mode": engine.ledger.mode,
            "note": "compute outside the original arm's budget; not part of the primary metric",
        }
    )

    temperature = temperature if temperature is not None else config.round_defaults.temperature
    sequences = backends.sequence.design(
        backbone=handle,
        target=config.target,
        count=count,
        temperature=temperature,
        id_prefix="cf",
    )
    engine.charge_stage(Stage.DESIGN, len(sequences), round_index=0)

    designs: list[DesignRecord] = []
    for sequence in sequences:
        record = DesignRecord(
            design_id=sequence.design_id,
            run_id=target_store.run_id,
            round_index=0,
            backbone_id=backbone_id,
            sequence=sequence.sequence,
            mpnn_score=sequence.mpnn_score,
        )
        record.scores = backends.folding.predict_complex(
            design=SequenceResult(
                design_id=record.design_id,
                backbone_id=backbone_id,
                sequence=record.sequence,
                mpnn_score=record.mpnn_score,
            ),
            backbone=handle,
            target=config.target,
            out_path=target_store.prediction_path(record.design_id),
        )
        designs.append(record)
    engine.charge_stage(Stage.PREDICT, len(designs), round_index=0)

    report = apply_filters(designs, thresholds)
    target_store.append_designs(designs)
    best = min((d.scores.interface_pae for d in designs if d.scores), default=None)
    verdict = (
        f"confirmed: {report.n_passed} of {len(designs)} designs on this backbone pass the "
        "filters, so abandoning it cost real passes"
        if report.n_passed > 0
        else f"not confirmed: none of {len(designs)} further designs on this backbone pass"
    )
    result = CounterfactualResult(
        run_id=target_store.run_id,
        backbone_id=backbone_id,
        n_designs=len(designs),
        n_passing=report.n_passed,
        best_interface_pae=best,
        gpu_seconds=engine.ledger.spent,
        original_best_interface_pae=original,
        verdict=verdict,
    )
    target_store.write_report(result.to_dict())
    return result


def _original_best(store: RunStore, backbone_id: str) -> float | None:
    best: float | None = None
    for record in store.read_rounds():
        value = (record.get("best_by_backbone") or {}).get(backbone_id)
        if value is None:
            continue
        if best is None or float(value) < best:
            best = float(value)
    return best


def _config_from_manifest(manifest: dict[str, Any]) -> RunConfig:
    raw = dict(manifest.get("config") or {})
    if not raw:
        raise ValueError("manifest has no config; cannot rebuild the backend")
    # manifest_config stores paths relative to the directory the run was
    # launched from, so a counterfactual must be launched from the same place.
    return build_config(raw, base_dir=".")


def _thresholds_from_manifest(manifest: dict[str, Any], config: RunConfig) -> ThresholdSet:
    raw = manifest.get("thresholds") or {}
    name = raw.get("name", config.threshold_set)
    try:
        return get_threshold_set(name)
    except KeyError:
        # An overridden set is not in the published registry; rebuild it from
        # the config rather than silently falling back to published values.
        return config.thresholds()
