"""Builders shared by the tests.

Kept out of ``conftest.py`` so test modules can import them directly rather
than threading everything through fixtures.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from protein_binder.config import RunConfig, build_config
from protein_binder.types import ComplexScores, DesignRecord


def make_config(tmp_path: Path, target_pdb: Path, **overrides: Any) -> RunConfig:
    """A small, fast run config for tests.

    The budget is sized so a run finishes in a couple of rounds: these tests
    check the machinery, not the science.
    """
    raw: dict[str, Any] = {
        "target": {
            "name": "test-target",
            "pdb_path": str(target_pdb),
            "target_chain": "A",
            "hotspots": ["A408", "A417", "A418", "A419", "A429", "A430"],
        },
        "budget_seconds": 1200.0,
        "threshold_set": "default",
        "round_defaults": {
            "n_backbones": 2,
            "seqs_per_backbone": 4,
            "length_min": 55,
            "length_max": 75,
            "temperature": 0.1,
        },
        "agent": {"policy": "heuristic", "max_rounds": 6},
        "backend": {"kind": "simulated", "folding_model": "boltz2"},
        "runs_dir": str(tmp_path / "runs"),
    }
    raw.update(overrides)
    return build_config(raw, base_dir=tmp_path)


def design_with(
    design_id: str = "d0",
    *,
    backbone_id: str = "bb0",
    round_index: int = 0,
    plddt: float = 90.0,
    ptm: float = 0.8,
    iptm: float = 0.7,
    interface_pae: float = 6.0,
    binder_rmsd: float = 1.0,
    scored: bool = True,
) -> DesignRecord:
    """A design record with controllable scores, for filter and analysis tests."""
    record = DesignRecord(
        design_id=design_id,
        run_id="test-run",
        round_index=round_index,
        backbone_id=backbone_id,
        sequence="A" * 60,
        mpnn_score=0.8,
    )
    if scored:
        record.scores = ComplexScores(
            plddt=plddt,
            ptm=ptm,
            iptm=iptm,
            interface_pae=interface_pae,
            binder_rmsd=binder_rmsd,
            model="test",
        )
    return record
