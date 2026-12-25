"""Does this machine actually have what the config asks for?

SPEC.md budgets the whole first week for tool installation and puts a gate at
the end of it. This module is the cheap half of that gate: it checks that every
path, executable and data file the config names exists, before a run discovers
the same thing four hours in with the budget half spent.

What it does not do is run anything. A present `run_inference.py` is not a
working RFdiffusion — the weights may be missing, CUDA may be the wrong
version, the conda environment may be unactivated. Only a real round settles
that, which is the expensive half of the gate and the reason
`pbd check --config ... ` prints what it did *not* verify.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import RunConfig


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    fatal: bool = True
    """False for a check whose failure degrades the run rather than stopping it."""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "detail": self.detail, "fatal": self.fatal}


@dataclass(frozen=True)
class Readiness:
    backend_kind: str
    checks: tuple[Check, ...]
    not_verified: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks if check.fatal)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_kind": self.backend_kind,
            "ok": self.ok,
            "checks": [check.to_dict() for check in self.checks],
            "not_verified": list(self.not_verified),
        }


def _file(name: str, path: str | Path, *, fatal: bool = True, hint: str = "") -> Check:
    resolved = Path(path).expanduser()
    if resolved.is_file():
        return Check(name, True, str(resolved), fatal=fatal)
    suffix = f" — {hint}" if hint else ""
    return Check(name, False, f"missing: {resolved}{suffix}", fatal=fatal)


def _dir(name: str, path: str | Path, *, hint: str = "") -> Check:
    resolved = Path(path).expanduser()
    if resolved.is_dir():
        return Check(name, True, str(resolved))
    suffix = f" — {hint}" if hint else ""
    return Check(name, False, f"missing: {resolved}{suffix}")


def check_readiness(config: RunConfig) -> Readiness:
    """Every path the config names, checked for existence."""
    checks: list[Check] = [
        _file(
            "target structure",
            config.target.pdb_path,
            hint="run `python scripts/fetch_target.py`",
        )
    ]
    if config.target.reference_complex:
        checks.append(
            _file(
                "reference complex",
                config.target.reference_complex,
                hint="run `python scripts/fetch_target.py`",
            )
        )

    not_verified: list[str] = []
    backend = config.backend

    if backend.kind == "simulated":
        checks.append(
            Check(
                "backend",
                True,
                "simulated — no external tools needed, and no real scores produced",
            )
        )
        not_verified.append("Everything. The simulated backend invents its scores.")
        return Readiness(backend.kind, tuple(checks), tuple(not_verified))

    rf = Path(backend.rfdiffusion_dir or "").expanduser()
    checks.append(_dir("RFdiffusion install", rf, hint="clone RFdiffusion and set rfdiffusion_dir"))
    if rf.is_dir():
        checks.append(_file("RFdiffusion entry point", rf / "scripts" / "run_inference.py"))
        weights = rf / "models"
        checks.append(
            Check(
                "RFdiffusion weights",
                weights.is_dir() and any(weights.glob("*.pt")),
                str(weights) if weights.is_dir() else f"no *.pt under {weights}",
            )
        )

    mpnn = Path(backend.proteinmpnn_dir or "").expanduser()
    checks.append(
        _dir("ProteinMPNN install", mpnn, hint="clone ProteinMPNN and set proteinmpnn_dir")
    )
    if mpnn.is_dir():
        checks.append(_file("ProteinMPNN entry point", mpnn / "protein_mpnn_run.py"))

    if backend.folding_model == "boltz2":
        executable = backend.boltz_executable or "boltz"
        found = shutil.which(executable)
        checks.append(
            Check(
                "boltz executable",
                found is not None,
                found or f"{executable!r} is not on PATH — `pip install boltz`",
            )
        )
        not_verified.append(
            "Boltz-2 model weights. The CLI downloads them on first use, which is a "
            "several-gigabyte download that must not happen inside a timed round."
        )
    else:
        script = Path(__file__).resolve().parents[2] / "scripts" / "esmfold_score.py"
        checks.append(_file("ESMFold scorer", script))
        not_verified.append(
            "The ESMFold environment. scripts/esmfold_score.py runs as a subprocess and "
            "needs fair-esm and torch in whichever interpreter runs it."
        )

    checks.append(
        Check(
            "GPU requested",
            backend.device == "cuda",
            f"device = {backend.device!r}",
            fatal=False,
        )
    )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        checks.append(
            Check("CUDA_VISIBLE_DEVICES", visible != "", visible or "set but empty", fatal=False)
        )

    not_verified += [
        "That any of these tools runs. Presence on disk is not a working install: "
        "weights, CUDA version and the active environment are all untested here.",
        "Per-stage timings. cost_model is estimated until a round is timed; "
        "`pbd preflight` says what the estimate implies.",
    ]
    return Readiness(backend.kind, tuple(checks), tuple(not_verified))


def format_readiness(report: Readiness) -> str:
    lines = [f"# Readiness: {report.backend_kind} backend", ""]
    for check in report.checks:
        mark = "ok  " if check.ok else "FAIL" if check.fatal else "warn"
        lines.append(f"- [{mark}] {check.name}: {check.detail}")
    lines += ["", "## Not verified here", ""]
    lines += [f"- {item}" for item in report.not_verified]
    lines += ["", f"**{'Ready' if report.ok else 'Not ready'}** for a run with this config."]
    return "\n".join(lines) + "\n"
