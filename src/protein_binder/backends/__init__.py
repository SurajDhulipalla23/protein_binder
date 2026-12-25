"""Pipeline backends.

Two implementations of the same four-stage protocol:

``simulated``
    A deterministic simulator. No GPU, no weights, reproducible from a seed.
    It exists so the server, the arms, the decision log and the taxonomy can be
    exercised and tested without a rented GPU. Its scores are made up; they are
    not predictions about any protein and must never be reported as results.

``subprocess``
    Thin wrappers over real RFdiffusion, ProteinMPNN and Boltz-2 / ESMFold.
    These construct command lines and parse outputs; they need the real tools
    installed and have not been exercised against them in this repository's CI.
"""

from __future__ import annotations

from ..config import RunConfig
from .base import AffinityBackend, Backends, DiffusionBackend, FoldingBackend, SequenceBackend
from .simulated import SimulatedBackend

__all__ = [
    "AffinityBackend",
    "Backends",
    "DiffusionBackend",
    "FoldingBackend",
    "SequenceBackend",
    "SimulatedBackend",
    "build_backends",
]


def build_backends(config: RunConfig, *, seed: int) -> Backends:
    """Construct the backend set named by the config."""
    if config.backend.kind == "simulated":
        backend = SimulatedBackend(seed=seed, folding_model=config.backend.folding_model)
        return Backends(
            diffusion=backend,
            sequence=backend,
            folding=backend,
            affinity=backend,
            provenance=backend.provenance(),
        )
    if config.backend.kind == "subprocess":
        # Imported lazily: the real wrappers assume external checkouts exist and
        # raise on construction if they do not, which should not happen to
        # anyone running the simulated arms or the tests.
        from .subprocess_backend import build_subprocess_backends

        return build_subprocess_backends(config, seed=seed)
    raise ValueError(f"unknown backend kind {config.backend.kind!r}")
