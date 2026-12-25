"""Diversity of passing designs.

The secondary metric in SPEC.md is the number of distinct backbone clusters the
passing designs come from. The hypothesis is that the agent loses on this
measure because it collapses onto the first family that scores well, so the
metric has to be computed the same way for every arm, from the backbone
structures themselves rather than from any label the pipeline attached.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .structure import read_pdb, rmsd_matrix, single_linkage_clusters
from .types import DesignRecord


@dataclass(frozen=True)
class DiversityReport:
    n_passing: int
    n_clusters: int
    cluster_sizes: Mapping[int, int]
    cluster_of_backbone: Mapping[str, int]
    largest_cluster_share: float
    method: str
    cutoff: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_passing": self.n_passing,
            "n_clusters": self.n_clusters,
            "cluster_sizes": {str(k): v for k, v in self.cluster_sizes.items()},
            "cluster_of_backbone": dict(self.cluster_of_backbone),
            "largest_cluster_share": round(self.largest_cluster_share, 6),
            "method": self.method,
            "cutoff": self.cutoff,
        }


def cluster_passing_designs(
    designs: Sequence[DesignRecord],
    backbone_paths: Mapping[str, str | Path],
    *,
    cutoff: float = 3.0,
) -> DiversityReport:
    """Cluster the backbones behind the passing designs by superposed CA RMSD.

    Backbones of different lengths are never joined (their RMSD is ``inf``),
    which is the right behaviour here: a 58-residue and a 92-residue binder are
    different families whatever their shared substructure.
    """
    passing = [d for d in designs if d.verdict is not None and d.verdict.passed]
    backbone_ids = sorted({d.backbone_id for d in passing})
    if not backbone_ids:
        return DiversityReport(
            n_passing=0,
            n_clusters=0,
            cluster_sizes={},
            cluster_of_backbone={},
            largest_cluster_share=0.0,
            method=f"single-linkage CA RMSD < {cutoff} A",
            cutoff=cutoff,
        )

    coords: dict[str, np.ndarray] = {}
    missing: list[str] = []
    for backbone_id in backbone_ids:
        path = backbone_paths.get(backbone_id)
        if path is None or not Path(path).exists():
            missing.append(backbone_id)
            continue
        structure = read_pdb(path)
        coords[backbone_id] = structure.ca_coords()

    if missing and not coords:
        raise FileNotFoundError(
            "no backbone structures available for the passing designs; diversity cannot "
            f"be computed (missing: {missing[:5]})"
        )

    ids, distances = rmsd_matrix(coords)
    assignment = single_linkage_clusters(ids, distances, cutoff)
    # A backbone whose file is gone counts as its own singleton cluster rather
    # than being dropped, so a missing file cannot inflate apparent collapse.
    next_label = (max(assignment.values()) + 1) if assignment else 0
    for backbone_id in missing:
        assignment[backbone_id] = next_label
        next_label += 1

    sizes: dict[int, int] = {}
    for design in passing:
        label = assignment[design.backbone_id]
        sizes[label] = sizes.get(label, 0) + 1

    largest = max(sizes.values()) if sizes else 0
    return DiversityReport(
        n_passing=len(passing),
        n_clusters=len(sizes),
        cluster_sizes=sizes,
        cluster_of_backbone=assignment,
        largest_cluster_share=largest / len(passing) if passing else 0.0,
        method=f"single-linkage CA RMSD < {cutoff} A"
        + (f"; {len(missing)} backbone file(s) missing, counted as singletons" if missing else ""),
        cutoff=cutoff,
    )
