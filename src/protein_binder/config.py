"""Run configuration.

One YAML file fixes everything that must be held constant across the three
arms: the target, the hotspots, the threshold set, the budget and the backend.
An arm may vary only its policy. Anything else that differs between arms
invalidates the comparison, so the loader rejects unknown keys rather than
silently ignoring a typo that would quietly change an arm.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .budget import CostModel
from .filters import ThresholdSet, get_threshold_set
from .types import TargetSpec


@dataclass(frozen=True)
class BackendConfig:
    """Which implementation runs each stage.

    ``simulated`` runs the deterministic simulator in
    :mod:`protein_binder.backends.simulated`: no GPU, no weights, reproducible
    from the seed. It exists to exercise the plumbing, the arms and the
    taxonomy without a rented GPU — numbers from it are not scientific results
    and the report must not present them as such.

    ``subprocess`` shells out to real RFdiffusion / ProteinMPNN / Boltz-2.
    """

    kind: str = "simulated"
    rfdiffusion_dir: str | None = None
    proteinmpnn_dir: str | None = None
    folding_model: str = "boltz2"
    boltz_executable: str = "boltz"
    python_executable: str | None = None
    extra_args: Mapping[str, list[str]] = field(default_factory=dict)
    device: str = "cuda"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "extra_args": {k: list(v) for k, v in self.extra_args.items()}}


@dataclass(frozen=True)
class RoundDefaults:
    """The parameters a round starts from. The fixed arm never leaves these."""

    n_backbones: int = 8
    seqs_per_backbone: int = 8
    length_min: int = 55
    length_max: int = 95
    temperature: float = 0.1
    score_affinity: bool = False

    @property
    def length_range(self) -> tuple[int, int]:
        return (self.length_min, self.length_max)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AgentConfig:
    """Knobs for the adaptive policies.

    ``max_rounds`` is a safety stop only; the budget is what ends a run.
    """

    policy: str = "heuristic"
    max_rounds: int = 24
    min_round_designs: int = 4
    claude_model: str = "claude-fable-5-2"
    claude_max_tokens: int = 2048
    allow_hotspot_changes: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunConfig:
    """Everything held constant across arms, plus the arm's own policy config."""

    target: TargetSpec
    budget_seconds: float = 21_600.0
    threshold_set: str = "default"
    threshold_overrides: Mapping[str, float] = field(default_factory=dict)
    round_defaults: RoundDefaults = field(default_factory=RoundDefaults)
    agent: AgentConfig = field(default_factory=AgentConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)
    cost_model: CostModel = field(default_factory=CostModel)
    diversity_rmsd_cutoff: float = 3.0
    runs_dir: str = "runs"
    notes: str = ""

    @property
    def accounting_mode(self) -> str:
        """Simulated backends charge from the cost model, real ones from the clock."""
        return "measured" if self.backend.kind == "subprocess" else "simulated"

    def thresholds(self) -> ThresholdSet:
        return get_threshold_set(self.threshold_set, self.threshold_overrides)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target.to_dict(),
            "budget_seconds": self.budget_seconds,
            "threshold_set": self.threshold_set,
            "threshold_overrides": dict(self.threshold_overrides),
            "round_defaults": self.round_defaults.to_dict(),
            "agent": self.agent.to_dict(),
            "backend": self.backend.to_dict(),
            "cost_model": self.cost_model.to_dict(),
            "diversity_rmsd_cutoff": self.diversity_rmsd_cutoff,
            "runs_dir": self.runs_dir,
            "notes": self.notes,
        }


def manifest_config(config: RunConfig, *, base: str | Path | None = None) -> dict[str, Any]:
    """The config as it should be recorded in a run manifest.

    Paths that sit inside ``base`` (the working directory by default) are stored
    relative to it. Two reasons: an absolute path from the machine that produced
    a run is meaningless on any other machine, and decision logs are committed as
    data, so a manifest full of ``/home/<someone>/...`` publishes the operator's
    directory layout along with the result. Paths outside ``base`` are left as
    they are rather than being mangled into ``../../..`` chains.
    """
    base_path = Path(base or Path.cwd()).resolve()
    payload = config.to_dict()
    target = payload["target"]
    for key in ("pdb_path", "reference_complex"):
        value = target.get(key)
        if not value:
            continue
        try:
            resolved = Path(value).resolve()
        except OSError:  # pragma: no cover - unresolvable path
            continue
        if resolved.is_relative_to(base_path):
            target[key] = str(resolved.relative_to(base_path))
    return payload


def load_config(path: str | Path) -> RunConfig:
    """Load and validate a run config, resolving paths relative to the file."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path} must contain a YAML mapping")
    return build_config(raw, base_dir=path.parent)


def build_config(raw: Mapping[str, Any], *, base_dir: str | Path = ".") -> RunConfig:
    known = {
        "target",
        "budget_seconds",
        "threshold_set",
        "threshold_overrides",
        "round_defaults",
        "agent",
        "backend",
        "cost_model",
        "diversity_rmsd_cutoff",
        "runs_dir",
        "notes",
    }
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}; known: {sorted(known)}")

    target_raw = raw.get("target")
    if not isinstance(target_raw, Mapping):
        raise ValueError("config must define a 'target' mapping")
    target = _build_target(target_raw, base_dir=base_dir)

    config = RunConfig(
        target=target,
        budget_seconds=float(raw.get("budget_seconds", 21_600.0)),
        threshold_set=str(raw.get("threshold_set", "default")),
        threshold_overrides=dict(raw.get("threshold_overrides") or {}),
        round_defaults=_build(RoundDefaults, raw.get("round_defaults")),
        agent=_build(AgentConfig, raw.get("agent")),
        backend=_build(BackendConfig, raw.get("backend")),
        cost_model=_build(CostModel, raw.get("cost_model")),
        diversity_rmsd_cutoff=float(raw.get("diversity_rmsd_cutoff", 3.0)),
        runs_dir=str(raw.get("runs_dir", "runs")),
        notes=str(raw.get("notes", "")),
    )
    _validate(config)
    return config


def _build_target(raw: Mapping[str, Any], *, base_dir: str | Path) -> TargetSpec:
    known = {
        "name",
        "pdb_path",
        "target_chain",
        "hotspots",
        "reference_complex",
        "reference_binder_chain",
    }
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown target keys: {sorted(unknown)}")
    for required in ("name", "pdb_path", "target_chain"):
        if not raw.get(required):
            raise ValueError(f"target.{required} is required")

    def resolve(value: str | None) -> str | None:
        if value is None:
            return None
        candidate = Path(value)
        return str(candidate if candidate.is_absolute() else Path(base_dir) / candidate)

    hotspots = tuple(str(h) for h in raw.get("hotspots") or ())
    if not hotspots:
        raise ValueError(
            "target.hotspots is required: define it with `pbd hotspots` from a reference "
            "complex so the choice is reproducible, then paste the result here"
        )
    return TargetSpec(
        name=str(raw["name"]),
        pdb_path=resolve(str(raw["pdb_path"])) or "",
        target_chain=str(raw["target_chain"]),
        hotspots=hotspots,
        reference_complex=resolve(raw.get("reference_complex")),
        reference_binder_chain=raw.get("reference_binder_chain"),
    )


def _build(cls: type, raw: Any) -> Any:
    if raw is None:
        return cls()
    if not isinstance(raw, Mapping):
        raise ValueError(f"expected a mapping for {cls.__name__}")
    fields = cls.__dataclass_fields__  # type: ignore[attr-defined]
    unknown = set(raw) - set(fields)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**dict(raw))


def _validate(config: RunConfig) -> None:
    if config.budget_seconds <= 0:
        raise ValueError("budget_seconds must be positive")
    low, high = config.round_defaults.length_range
    if low <= 0 or high < low:
        raise ValueError(f"invalid binder length range: {low}-{high}")
    if not 0.0 < config.round_defaults.temperature <= 2.0:
        raise ValueError("round_defaults.temperature must be in (0, 2]")
    if config.backend.kind not in {"simulated", "subprocess"}:
        raise ValueError("backend.kind must be 'simulated' or 'subprocess'")
    if config.backend.folding_model not in {"boltz2", "esmfold"}:
        raise ValueError("backend.folding_model must be 'boltz2' or 'esmfold'")
    if config.agent.policy not in {"heuristic", "claude"}:
        raise ValueError("agent.policy must be 'heuristic' or 'claude'")
    if config.round_defaults.n_backbones <= 0 or config.round_defaults.seqs_per_backbone <= 0:
        raise ValueError("round_defaults counts must be positive")
    # Catch the one inconsistency that would silently invalidate the primary
    # metric: a cost model flagged as measured under the simulated backend.
    if config.backend.kind == "simulated" and config.cost_model.measured:
        raise ValueError(
            "cost_model.measured is true but backend.kind is 'simulated'; a simulated run "
            "cannot produce measured timings. Set measured: false, or use the subprocess backend."
        )
    config.thresholds()  # raises on an unknown threshold set or bad override
