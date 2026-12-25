"""The MCP server: six tools over the design pipeline.

**The design decision this project is about.** ``predict_complex`` returns five
numbers instead of a structure. A PDB file of a 400-residue complex is roughly
300 KB of text; a handful of those would fill the context window and the agent
loop would end after two or three calls. Every tool here therefore writes
structures to disk and returns a *handle* plus summary statistics. Coordinates
never enter the conversation. That constraint is not an implementation detail —
it is what makes an agent loop over a scientific pipeline possible at all.

The tool logic lives in :class:`ToolSession`, which is plain Python and needs no
MCP dependency, so it can be tested directly. :func:`build_server` is the thin
adapter that exposes it over MCP.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backends import build_backends
from .config import RunConfig, load_config, manifest_config
from .engine import DesignEngine, make_ledger
from .filters import apply_filters, get_threshold_set, summarise_scores
from .runstore import RunStore, new_run_id
from .types import DesignRecord, SequenceResult, Stage

MAX_BACKBONES_PER_CALL = 32
MAX_SEQUENCES_PER_CALL = 64
MAX_PREDICTIONS_PER_CALL = 64


class ToolError(RuntimeError):
    """A tool was called with arguments the session cannot honour."""


@dataclass
class ToolSession:
    """One agent session: at most one active run, created on first use.

    The session owns the budget. Every tool charges it and every tool reports
    what is left, so an agent cannot overspend by accident and cannot be
    surprised by a run that stops.
    """

    config: RunConfig
    seed: int = 0
    base_dir: Path | None = None
    engine: DesignEngine | None = None
    store: RunStore | None = None
    _round_index: int = 0
    _call_counter: int = 0
    _pending: dict[str, DesignRecord] = field(default_factory=dict)

    # -- run lifecycle -------------------------------------------------------

    def _ensure_run(self) -> DesignEngine:
        if self.engine is not None:
            return self.engine
        runs_dir = self.base_dir or Path(self.config.runs_dir)
        run_id = new_run_id("mcp", self.seed)
        store = RunStore.create(runs_dir, run_id)
        backends = build_backends(self.config, seed=self.seed)
        thresholds = self.config.thresholds()
        engine = DesignEngine(
            config=self.config,
            store=store,
            backends=backends,
            ledger=make_ledger(self.config),
            thresholds=thresholds,
            cost_model=self.config.cost_model,
        )
        store.write_manifest(
            {
                "run_id": run_id,
                "arm": "mcp",
                "policy": "mcp-client",
                "seed": self.seed,
                "config": manifest_config(self.config),
                "thresholds": thresholds.to_dict(),
                "backend": dict(backends.provenance),
                "accounting_mode": engine.ledger.mode,
            }
        )
        self.store = store
        self.engine = engine
        return engine

    def _check_run(self, run_id: str | None) -> DesignEngine:
        engine = self._ensure_run()
        if run_id and self.store is not None and run_id != self.store.run_id:
            raise ToolError(
                f"this session is working on run {self.store.run_id}; it cannot act on "
                f"{run_id}. Start a new session to work on another run."
            )
        return engine

    # -- tool 1 --------------------------------------------------------------

    def diffuse_backbones(
        self,
        *,
        hotspots: Sequence[str] | None = None,
        length_min: int | None = None,
        length_max: int | None = None,
        count: int = 8,
        reason: str = "",
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Generate binder backbones against a set of hotspot residues."""
        engine = self._check_run(run_id)
        count = _bounded(count, 1, MAX_BACKBONES_PER_CALL, "count")
        low, high = self.config.round_defaults.length_range
        low = _bounded(length_min or low, 20, 200, "length_min")
        high = _bounded(length_max or high, low, 200, "length_max")
        chosen = tuple(hotspots or self.config.target.hotspots)
        _check_hotspots(chosen, self.config)

        affordable = engine.affordable_units(Stage.DIFFUSE, count)
        if affordable == 0:
            return self._budget_refusal(engine, "diffuse_backbones", count)

        self._round_index += 1
        handles = engine.backends.diffusion.diffuse(
            target=self.config.target,
            hotspots=chosen,
            length_range=(low, high),
            count=affordable,
            round_index=self._round_index,
            out_dir=engine.store.backbone_dir,
            id_prefix=f"m{self._next_call():03d}",
        )
        charged = engine.charge_stage(Stage.DIFFUSE, len(handles), round_index=self._round_index)
        for handle in handles:
            engine.backbones[handle.backbone_id] = handle
        engine.log(
            round_index=self._round_index,
            tool="diffuse_backbones",
            params={
                "count": count,
                "produced": len(handles),
                "hotspots": list(chosen),
                "length_range": [low, high],
            },
            evidence={},
            stated_reason=reason,
            gpu_seconds=charged,
        )
        return {
            "run_id": engine.store.run_id,
            "backbones": [
                {"backbone_id": h.backbone_id, "length": h.length, "path": h.path} for h in handles
            ],
            "requested": count,
            "produced": len(handles),
            "gpu_seconds": round(charged, 1),
            "budget_remaining_s": round(engine.ledger.remaining, 1),
            "note": _truncation_note(count, len(handles)),
        }

    # -- tool 2 --------------------------------------------------------------

    def design_sequences(
        self,
        *,
        backbone_id: str,
        count: int = 8,
        temperature: float = 0.1,
        reason: str = "",
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Inverse-fold sequences for one backbone."""
        engine = self._check_run(run_id)
        handle = engine.backbones.get(backbone_id)
        if handle is None:
            raise ToolError(
                f"unknown backbone {backbone_id!r}; call diffuse_backbones first. "
                f"Known: {sorted(engine.backbones)[:10]}"
            )
        count = _bounded(count, 1, MAX_SEQUENCES_PER_CALL, "count")
        temperature = float(_bounded(temperature, 0.01, 1.0, "temperature"))

        affordable = engine.affordable_units(Stage.DESIGN, count)
        if affordable == 0:
            return self._budget_refusal(engine, "design_sequences", count)

        sequences = engine.backends.sequence.design(
            backbone=handle,
            target=self.config.target,
            count=affordable,
            temperature=temperature,
            id_prefix=f"m{self._next_call():03d}",
        )
        charged = engine.charge_stage(Stage.DESIGN, len(sequences), round_index=self._round_index)
        for sequence in sequences:
            self._pending[sequence.design_id] = DesignRecord(
                design_id=sequence.design_id,
                run_id=engine.store.run_id,
                round_index=self._round_index,
                backbone_id=handle.backbone_id,
                sequence=sequence.sequence,
                mpnn_score=sequence.mpnn_score,
                family=handle.family,
            )
        engine.log(
            round_index=self._round_index,
            tool="design_sequences",
            params={"backbone": backbone_id, "n": len(sequences), "temperature": temperature},
            evidence={"best_mpnn_score": min((s.mpnn_score for s in sequences), default=None)},
            stated_reason=reason,
            gpu_seconds=charged,
        )
        return {
            "run_id": engine.store.run_id,
            "backbone_id": backbone_id,
            "sequences": [
                {
                    "design_id": s.design_id,
                    "length": s.length,
                    "mpnn_score": s.mpnn_score,
                }
                for s in sequences
            ],
            "gpu_seconds": round(charged, 1),
            "budget_remaining_s": round(engine.ledger.remaining, 1),
            "note": _truncation_note(count, len(sequences)),
        }

    # -- tool 3 --------------------------------------------------------------

    def predict_complex(
        self,
        *,
        design_ids: Sequence[str] | str,
        reason: str = "",
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Refold designs in complex with the target and return the five scores.

        This is the tool the whole design is built around: it returns pLDDT,
        pTM, ipTM, interface pAE and the binder-aligned RMSD, and writes the
        predicted structure to disk under a handle. The structure is never
        returned.
        """
        engine = self._check_run(run_id)
        ids = [design_ids] if isinstance(design_ids, str) else list(design_ids)
        if not ids:
            raise ToolError("design_ids is empty")
        if len(ids) > MAX_PREDICTIONS_PER_CALL:
            raise ToolError(
                f"{len(ids)} designs in one call; the limit is {MAX_PREDICTIONS_PER_CALL}. "
                "Refolding is the most expensive stage — split the call so the budget is "
                "spent in observable steps."
            )
        unknown = [d for d in ids if d not in self._pending and d not in _ids(engine.designs)]
        if unknown:
            raise ToolError(f"unknown design ids: {unknown[:10]}")

        affordable = engine.affordable_units(Stage.PREDICT, len(ids))
        if affordable == 0:
            return self._budget_refusal(engine, "predict_complex", len(ids))

        results: list[dict[str, Any]] = []
        scored = 0
        for design_id in ids[:affordable]:
            record = self._pending.get(design_id) or _find(engine.designs, design_id)
            if record is None:  # pragma: no cover - guarded above
                continue
            backbone = engine.backbones[record.backbone_id]
            record.scores = engine.backends.folding.predict_complex(
                design=SequenceResult(
                    design_id=record.design_id,
                    backbone_id=record.backbone_id,
                    sequence=record.sequence,
                    mpnn_score=record.mpnn_score,
                ),
                backbone=backbone,
                target=self.config.target,
                out_path=engine.store.prediction_path(record.design_id),
            )
            scored += 1
            results.append(
                {
                    "design_id": record.design_id,
                    "backbone_id": record.backbone_id,
                    **record.scores.to_dict(),
                }
            )
            if design_id in self._pending:
                engine.designs.append(record)
                engine.store.append_design(record)
                del self._pending[design_id]

        charged = engine.charge_stage(Stage.PREDICT, scored, round_index=self._round_index)
        best = min((r["interface_pae"] for r in results), default=None)
        engine.log(
            round_index=self._round_index,
            tool="predict_complex",
            params={"n_requested": len(ids), "n_scored": scored},
            evidence={"best_interface_pae": best},
            stated_reason=reason,
            gpu_seconds=charged,
        )
        return {
            "run_id": engine.store.run_id,
            "scores": results,
            "n_scored": scored,
            "gpu_seconds": round(charged, 1),
            "budget_remaining_s": round(engine.ledger.remaining, 1),
            "note": _truncation_note(len(ids), scored),
        }

    # -- tool 4 --------------------------------------------------------------

    def score_affinity(
        self, *, design_ids: Sequence[str] | str, run_id: str | None = None
    ) -> dict[str, Any]:
        """Predict binding affinity for scored designs.

        Not available for protein binders with the real backend — see
        :class:`~protein_binder.backends.subprocess_backend.UnavailableAffinityBackend`.
        The tool stays in the surface so the refusal is visible to the agent
        rather than hidden behind a configuration flag.
        """
        engine = self._check_run(run_id)
        ids = [design_ids] if isinstance(design_ids, str) else list(design_ids)
        affordable = engine.affordable_units(Stage.AFFINITY, len(ids))
        if affordable == 0:
            return self._budget_refusal(engine, "score_affinity", len(ids))

        results: list[dict[str, Any]] = []
        scored = 0
        for design_id in ids[:affordable]:
            record = _find(engine.designs, design_id) or self._pending.get(design_id)
            if record is None:
                raise ToolError(f"unknown design id {design_id!r}")
            record.affinity = engine.backends.affinity.score_affinity(
                design=SequenceResult(
                    design_id=record.design_id,
                    backbone_id=record.backbone_id,
                    sequence=record.sequence,
                    mpnn_score=record.mpnn_score,
                ),
                target=self.config.target,
            )
            scored += 1
            results.append({"design_id": design_id, **record.affinity.to_dict()})
        charged = engine.charge_stage(Stage.AFFINITY, scored, round_index=self._round_index)
        engine.log(
            round_index=self._round_index,
            tool="score_affinity",
            params={"n_requested": len(ids), "n_scored": scored},
            evidence={},
            stated_reason="",
            gpu_seconds=charged,
        )
        return {
            "run_id": engine.store.run_id,
            "affinities": results,
            "gpu_seconds": round(charged, 1),
            "budget_remaining_s": round(engine.ledger.remaining, 1),
        }

    # -- tool 5 --------------------------------------------------------------

    def apply_filters(
        self, *, threshold_set: str | None = None, run_id: str | None = None
    ) -> dict[str, Any]:
        """Score every design in the run against a published threshold set."""
        engine = self._check_run(run_id)
        thresholds = get_threshold_set(threshold_set) if threshold_set else engine.thresholds
        report = apply_filters(engine.designs, thresholds)
        engine.log(
            round_index=self._round_index,
            tool="apply_filters",
            params={"threshold_set": thresholds.name, "n_designs": len(engine.designs)},
            evidence={
                "n_passed": report.n_passed,
                "pass_rate": round(report.pass_rate, 4),
                "sole_failure_counts": dict(report.sole_failure_counts),
            },
            stated_reason="",
            gpu_seconds=0.0,
        )
        return {
            "run_id": engine.store.run_id,
            **report.to_dict(),
            "thresholds": thresholds.to_dict(),
            "budget_remaining_s": round(engine.ledger.remaining, 1),
        }

    # -- tool 6 --------------------------------------------------------------

    def get_run_summary(self, *, run_id: str | None = None) -> dict[str, Any]:
        """Score distributions, GPU-seconds spent and budget remaining."""
        engine = self._check_run(run_id)
        return {
            **engine.run_summary(),
            "score_distributions": summarise_scores(engine.designs),
            "backbones_known": len(engine.backbones),
            "designs_awaiting_prediction": len(self._pending),
        }

    # -- helpers -------------------------------------------------------------

    def _budget_refusal(self, engine: DesignEngine, tool: str, requested: int) -> dict[str, Any]:
        engine.log(
            round_index=self._round_index,
            tool=tool,
            params={"requested": requested, "produced": 0},
            evidence={"budget_remaining_s": round(engine.ledger.remaining, 1)},
            stated_reason="refused: the remaining budget cannot pay for one unit of this stage",
            gpu_seconds=0.0,
        )
        return {
            "run_id": engine.store.run_id,
            "refused": True,
            "reason": "insufficient budget for even one unit of this stage",
            "budget_remaining_s": round(engine.ledger.remaining, 1),
            "requested": requested,
            "produced": 0,
        }

    def _next_call(self) -> int:
        self._call_counter += 1
        return self._call_counter


def _ids(designs: Sequence[DesignRecord]) -> set[str]:
    return {d.design_id for d in designs}


def _find(designs: Sequence[DesignRecord], design_id: str) -> DesignRecord | None:
    return next((d for d in designs if d.design_id == design_id), None)


def _bounded(value: Any, low: float, high: float, name: str) -> Any:
    try:
        number = type(low)(value)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"{name} must be a number, got {value!r}") from exc
    if not low <= number <= high:
        raise ToolError(f"{name} must be between {low} and {high}, got {number}")
    return number


def _check_hotspots(hotspots: Sequence[str], config: RunConfig) -> None:
    """Hotspots must come from the set the config declared.

    An agent may move the epitope within the recorded surface, but inventing
    residues elsewhere on the target changes the task rather than adapting to
    it, and would make the arms incomparable.
    """
    declared = set(config.target.hotspots)
    unknown = [h for h in hotspots if h not in declared]
    if unknown:
        raise ToolError(
            f"hotspots {unknown} are not in the target's recorded hotspot set. "
            f"Declared: {sorted(declared)}. Redefine them with `pbd hotspots` if the "
            "surface itself should change."
        )
    if not hotspots:
        raise ToolError("at least one hotspot is required")


def _truncation_note(requested: int, produced: int) -> str:
    if produced >= requested:
        return ""
    return (
        f"budget allowed only {produced} of {requested} units; the stage was clipped rather "
        "than overspending"
    )


def _load_server_class() -> Any:
    """``MCPServer`` (mcp 2.x) or ``FastMCP`` (mcp 1.x), whichever is installed."""
    errors: list[str] = []
    for module_name, attribute in (
        ("mcp.server.mcpserver", "MCPServer"),
        ("mcp.server.fastmcp", "FastMCP"),
    ):
        try:
            module = __import__(module_name, fromlist=[attribute])
        except ImportError as exc:
            errors.append(f"{module_name}: {exc}")
            continue
        return getattr(module, attribute)
    raise ImportError(
        "could not load an MCP server class. Install the extra with "
        "`pip install -e '.[mcp]'`. Import attempts:\n  " + "\n  ".join(errors)
    )


def build_server(config_path: str | Path, *, seed: int = 0, runs_dir: str | Path | None = None):
    """Build the MCP server exposing the six tools.

    Needs the ``mcp`` extra: ``pip install -e '.[mcp]'``.

    The SDK renamed ``FastMCP`` to ``MCPServer`` in 2.x and both are in use, so
    either is accepted. The decorator and ``run()`` surface this function relies
    on is the same in both.
    """
    server_class = _load_server_class()

    config = load_config(config_path)
    session = ToolSession(config=config, seed=seed, base_dir=Path(runs_dir) if runs_dir else None)
    server = server_class("protein-binder-design")

    @server.tool()
    def diffuse_backbones(
        count: int = 8,
        hotspots: list[str] | None = None,
        length_min: int | None = None,
        length_max: int | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        """Generate binder backbones with RFdiffusion against the target hotspots.

        Returns a run id and one handle per backbone. Structures are written to
        disk; coordinates are never returned.
        """
        return session.diffuse_backbones(
            count=count,
            hotspots=hotspots,
            length_min=length_min,
            length_max=length_max,
            reason=reason,
        )

    @server.tool()
    def design_sequences(
        backbone_id: str, count: int = 8, temperature: float = 0.1, reason: str = ""
    ) -> dict[str, Any]:
        """Design sequences for one backbone with ProteinMPNN.

        Returns a design id and a ProteinMPNN score per sequence. Lower scores
        are better.
        """
        return session.design_sequences(
            backbone_id=backbone_id, count=count, temperature=temperature, reason=reason
        )

    @server.tool()
    def predict_complex(design_ids: list[str], reason: str = "") -> dict[str, Any]:
        """Refold designs in complex with the target and score the interface.

        Returns pLDDT, pTM, ipTM, interface pAE and design-to-refold RMSD per
        design. This is the most expensive stage; call it in batches you intend
        to act on.
        """
        return session.predict_complex(design_ids=design_ids, reason=reason)

    @server.tool()
    def score_affinity(design_ids: list[str]) -> dict[str, Any]:
        """Predict binding affinity for scored designs, where a model supports it."""
        return session.score_affinity(design_ids=design_ids)

    @server.tool()
    def apply_filters(threshold_set: str | None = None) -> dict[str, Any]:
        """Apply a published threshold set and return pass/fail with a per-filter breakdown."""
        return session.apply_filters(threshold_set=threshold_set)

    @server.tool()
    def get_run_summary() -> dict[str, Any]:
        """Score distributions, GPU-seconds spent and budget remaining for this run."""
        return session.get_run_summary()

    return server


__all__ = ["ToolError", "ToolSession", "build_server"]
