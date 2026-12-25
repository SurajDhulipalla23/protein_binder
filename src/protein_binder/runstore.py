"""On-disk layout for a run.

Everything a run produces lands under ``runs/<run_id>/`` and is append-only, so
an interrupted run still yields a readable partial record and the taxonomy can
be re-derived later from the files alone:

    manifest.json     config, seed, arm, budget, backend provenance
    designs.jsonl     one DesignRecord per line
    rounds.jsonl      one RoundSummary per line
    decisions.jsonl   the decision log, the schema in SPEC.md
    backbones/        generated backbone PDBs
    predictions/      refolded complex PDBs
    report.json       written once at the end

The MCP tools hand out ``run_id`` / ``backbone_id`` / ``design_id`` handles and
read them back through this store, which is what keeps coordinates out of the
model's context.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .types import Decision, DesignRecord, RoundSummary

DESIGNS = "designs.jsonl"
ROUNDS = "rounds.jsonl"
DECISIONS = "decisions.jsonl"
MANIFEST = "manifest.json"
REPORT = "report.json"


def new_run_id(arm: str, seed: int) -> str:
    """A run id that sorts by time and names its own arm and seed."""
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    return f"{stamp}-{arm}-s{seed}-{uuid.uuid4().hex[:6]}"


@dataclass
class RunStore:
    """Append-only run directory. One instance per run."""

    root: Path
    run_id: str

    @classmethod
    def create(cls, base_dir: str | Path, run_id: str) -> RunStore:
        root = Path(base_dir) / run_id
        if root.exists():
            raise FileExistsError(f"run directory already exists: {root}")
        for sub in ("", "backbones", "predictions", "sequences"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        return cls(root=root, run_id=run_id)

    @classmethod
    def open(cls, base_dir: str | Path, run_id: str) -> RunStore:
        root = Path(base_dir) / run_id
        if not root.is_dir():
            raise FileNotFoundError(f"no such run: {root}")
        return cls(root=root, run_id=run_id)

    # -- paths ---------------------------------------------------------------

    @property
    def backbone_dir(self) -> Path:
        return self.root / "backbones"

    @property
    def prediction_dir(self) -> Path:
        return self.root / "predictions"

    @property
    def sequence_dir(self) -> Path:
        return self.root / "sequences"

    def backbone_path(self, backbone_id: str) -> Path:
        return self.backbone_dir / f"{backbone_id}.pdb"

    def prediction_path(self, design_id: str) -> Path:
        return self.prediction_dir / f"{design_id}.pdb"

    # -- writes --------------------------------------------------------------

    def write_manifest(self, manifest: Mapping[str, Any]) -> None:
        _atomic_write_json(self.root / MANIFEST, manifest)

    def write_report(self, report: Mapping[str, Any]) -> None:
        _atomic_write_json(self.root / REPORT, report)

    def append_design(self, design: DesignRecord) -> None:
        _append_jsonl(self.root / DESIGNS, design.to_dict())

    def append_designs(self, designs: Iterable[DesignRecord]) -> None:
        for design in designs:
            self.append_design(design)

    def append_round(self, summary: RoundSummary) -> None:
        _append_jsonl(self.root / ROUNDS, summary.to_dict())

    def append_decision(self, decision: Decision) -> None:
        _append_jsonl(self.root / DECISIONS, decision.to_dict())

    def write_sequences_fasta(self, designs: Iterable[DesignRecord]) -> Path:
        """One FASTA per run, appended as designs are produced."""
        path = self.sequence_dir / "designs.fasta"
        with path.open("a", encoding="utf-8") as handle:
            for design in designs:
                handle.write(
                    f">{design.design_id} backbone={design.backbone_id} "
                    f"round={design.round_index} mpnn={design.mpnn_score:.4f}\n"
                    f"{design.sequence}\n"
                )
        return path

    # -- reads ---------------------------------------------------------------

    def read_manifest(self) -> dict[str, Any]:
        path = self.root / MANIFEST
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def read_designs(self) -> list[DesignRecord]:
        return [DesignRecord.from_dict(raw) for raw in _read_jsonl(self.root / DESIGNS)]

    def read_decisions(self) -> list[Decision]:
        return [Decision.from_dict(raw) for raw in _read_jsonl(self.root / DECISIONS)]

    def read_rounds(self) -> list[dict[str, Any]]:
        return list(_read_jsonl(self.root / ROUNDS))

    def read_report(self) -> dict[str, Any]:
        path = self.root / REPORT
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))


def iter_runs(base_dir: str | Path) -> Iterator[RunStore]:
    """Every run directory under ``base_dir`` that has a manifest."""
    base = Path(base_dir)
    if not base.is_dir():
        return
    for child in sorted(base.iterdir()):
        if child.is_dir() and (child / MANIFEST).exists():
            yield RunStore(root=child, run_id=child.name)


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, sort_keys=False, separators=(",", ":"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:  # pragma: no cover - corrupt file
                raise ValueError(f"{path}:{lineno} is not valid JSON: {exc}") from exc


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write via a temp file in the same directory, then rename.

    The manifest and report are read by the analysis tools while runs may still
    be in flight, so a half-written file would be read as a corrupt run.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
