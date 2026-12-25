"""Backend protocols.

Each stage is one call with an explicit unit count, because the unit count is
what the budget charges against. Every stage writes files to disk and returns
handles and numbers — never coordinates — which is the constraint the whole
tool surface is built around.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..types import (
    AffinityScores,
    BackboneHandle,
    ComplexScores,
    SequenceResult,
    TargetSpec,
)


@runtime_checkable
class DiffusionBackend(Protocol):
    def diffuse(
        self,
        *,
        target: TargetSpec,
        hotspots: Sequence[str],
        length_range: tuple[int, int],
        count: int,
        round_index: int,
        out_dir: Path,
        id_prefix: str,
    ) -> list[BackboneHandle]:
        """Generate ``count`` binder backbones against ``hotspots``."""
        ...


@runtime_checkable
class SequenceBackend(Protocol):
    def design(
        self,
        *,
        backbone: BackboneHandle,
        target: TargetSpec,
        count: int,
        temperature: float,
        id_prefix: str,
    ) -> list[SequenceResult]:
        """Inverse-fold ``count`` sequences for one backbone."""
        ...


@runtime_checkable
class FoldingBackend(Protocol):
    def predict_complex(
        self,
        *,
        design: SequenceResult,
        backbone: BackboneHandle,
        target: TargetSpec,
        out_path: Path,
    ) -> ComplexScores:
        """Refold the sequence in complex with the target and score it."""
        ...


@runtime_checkable
class AffinityBackend(Protocol):
    def score_affinity(self, *, design: SequenceResult, target: TargetSpec) -> AffinityScores:
        """Predict binding affinity for one design."""
        ...


@dataclass(frozen=True)
class Backends:
    """The four stages plus a provenance record for the manifest."""

    diffusion: DiffusionBackend
    sequence: SequenceBackend
    folding: FoldingBackend
    affinity: AffinityBackend
    provenance: Mapping[str, Any]
