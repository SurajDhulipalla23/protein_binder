"""Thin wrappers over the real design tools.

Each stage shells out to an existing open-source tool and parses its output.
Nothing here reimplements a model; the wrappers' whole job is to build a
command line, run it, and turn files on disk into the handful of numbers the
tool surface returns.

**Status.** These wrappers construct the documented command lines for
RFdiffusion, ProteinMPNN and Boltz-2 / ESMFold, but this repository's CI does
not run them: the tools need GPU weights and separate environments. Treat the
command lines as the starting point for the week-1 gate in SPEC.md — reproduce
one design round by hand, compare against what these produce, and fix the
wrapper rather than the notes. Every flag that affects a score is spelled out
explicitly instead of relying on a tool's defaults, because a default that
changes between versions would silently move the filter verdicts.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import RunConfig
from ..structure import interface_pae as interface_pae_from_matrix
from ..structure import kabsch_rmsd, read_pdb
from ..types import (
    AffinityScores,
    BackboneHandle,
    ComplexScores,
    SequenceResult,
    TargetSpec,
)
from .base import Backends

DEFAULT_TIMEOUT = 60 * 60  # one hour per stage call


class ToolError(RuntimeError):
    """A wrapped tool failed, or produced output the wrapper cannot read."""


class StageUnsupported(RuntimeError):
    """The requested stage is not meaningful for this target or model."""


def _run(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a tool, surfacing its own stderr when it fails.

    A design tool's error message is almost always more useful than anything a
    wrapper could add, so it is passed through rather than summarised.
    """
    merged = {**os.environ, **(env or {})}
    try:
        result = subprocess.run(
            list(command),
            cwd=str(cwd) if cwd else None,
            env=merged,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ToolError(f"executable not found: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise ToolError(
            f"{command[0]} timed out after {timeout}s; raise the stage timeout or "
            "reduce the batch size"
        ) from exc
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-25:]
        raise ToolError(
            f"{command[0]} exited {result.returncode}\n"
            + f"command: {' '.join(command)}\n"
            + "\n".join(tail)
        )
    return result


def _python(config: RunConfig) -> str:
    return config.backend.python_executable or sys.executable


def _require_dir(path: str | None, *, what: str, hint: str) -> Path:
    if not path:
        raise ToolError(f"{what} is not configured; set backend.{hint} in the run config")
    resolved = Path(path).expanduser()
    if not resolved.is_dir():
        raise ToolError(f"{what} not found at {resolved}")
    return resolved


# ---------------------------------------------------------------------------
# Stage 1: RFdiffusion
# ---------------------------------------------------------------------------


@dataclass
class RFdiffusionBackend:
    """Binder backbone generation.

    The contig string is the whole protocol: it pins the target chain and asks
    for a new chain of a length drawn from ``length_range``. Hotspots are
    passed through ``ppi.hotspot_res``, which is what makes this binder design
    rather than unconditional generation.
    """

    install_dir: Path
    python_executable: str
    extra_args: Sequence[str] = ()
    timeout: int = DEFAULT_TIMEOUT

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
        if count <= 0:
            return []
        out_dir.mkdir(parents=True, exist_ok=True)
        structure = read_pdb(target.pdb_path)
        residues = [a.resi for a in structure.chain_atoms(target.target_chain) if a.name == "CA"]
        if not residues:
            raise ToolError(
                f"target chain {target.target_chain!r} has no CA atoms in {target.pdb_path}"
            )
        low, high = length_range
        contig = f"[{target.target_chain}{min(residues)}-{max(residues)}/0 {low}-{high}]"
        prefix = out_dir / id_prefix
        command = [
            self.python_executable,
            str(self.install_dir / "scripts" / "run_inference.py"),
            f"inference.output_prefix={prefix}",
            f"inference.input_pdb={Path(target.pdb_path).resolve()}",
            f"contigmap.contigs={contig}",
            f"ppi.hotspot_res=[{','.join(hotspots)}]",
            f"inference.num_designs={count}",
            # Binder design is run without noise, following the Bennett et al.
            # protocol: noise at inference widens the backbone distribution and
            # lowers the in-silico success rate.
            "denoiser.noise_scale_ca=0",
            "denoiser.noise_scale_frame=0",
            *self.extra_args,
        ]
        _run(command, cwd=self.install_dir, timeout=self.timeout)

        handles: list[BackboneHandle] = []
        for i in range(count):
            produced = Path(f"{prefix}_{i}.pdb")
            if not produced.exists():
                raise ToolError(
                    f"RFdiffusion did not write {produced}; check its log for the failed design"
                )
            backbone_id = f"{id_prefix}_bb{i:03d}"
            final = out_dir / f"{backbone_id}.pdb"
            if produced != final:
                shutil.move(str(produced), final)
            binder_chain = _binder_chain(final, target.target_chain)
            length = len(read_pdb(final).residue_keys(binder_chain))
            handles.append(
                BackboneHandle(
                    backbone_id=backbone_id,
                    path=str(final),
                    length=length,
                    round_index=round_index,
                    family=None,
                )
            )
        return handles


def _binder_chain(pdb_path: Path, target_chain: str) -> str:
    """The chain RFdiffusion added, i.e. the one that is not the target."""
    chains = [c for c in read_pdb(pdb_path).chains if c != target_chain]
    if not chains:
        raise ToolError(f"{pdb_path} has no chain other than the target {target_chain!r}")
    return chains[0]


# ---------------------------------------------------------------------------
# Stage 2: ProteinMPNN
# ---------------------------------------------------------------------------


@dataclass
class ProteinMPNNBackend:
    """Inverse folding. Designs the binder chain only, keeping the target fixed."""

    install_dir: Path
    python_executable: str
    target_chain: str
    seed: int
    extra_args: Sequence[str] = ()
    timeout: int = DEFAULT_TIMEOUT

    def design(
        self,
        *,
        backbone: BackboneHandle,
        target: TargetSpec,
        count: int,
        temperature: float,
        id_prefix: str,
    ) -> list[SequenceResult]:
        if count <= 0:
            return []
        backbone_path = Path(backbone.path)
        binder_chain = _binder_chain(backbone_path, target.target_chain)
        out_folder = backbone_path.parent / f"mpnn_{backbone.backbone_id}"
        out_folder.mkdir(parents=True, exist_ok=True)
        command = [
            self.python_executable,
            str(self.install_dir / "protein_mpnn_run.py"),
            "--pdb_path",
            str(backbone_path),
            # Design the binder, condition on the target: this is the flag that
            # makes the sequences interface-aware rather than monomer designs.
            "--pdb_path_chains",
            binder_chain,
            "--out_folder",
            str(out_folder),
            "--num_seq_per_target",
            str(count),
            "--sampling_temp",
            str(temperature),
            "--seed",
            str(self.seed),
            "--batch_size",
            "1",
            *self.extra_args,
        ]
        _run(command, cwd=self.install_dir, timeout=self.timeout)

        fasta = out_folder / "seqs" / f"{backbone_path.stem}.fa"
        if not fasta.exists():
            raise ToolError(f"ProteinMPNN wrote no sequences at {fasta}")
        parsed = parse_mpnn_fasta(fasta.read_text(encoding="utf-8"))
        if len(parsed) < count:
            raise ToolError(f"expected {count} sequences in {fasta}, found {len(parsed)}")
        return [
            SequenceResult(
                design_id=f"{id_prefix}_{backbone.backbone_id}_s{i:03d}",
                backbone_id=backbone.backbone_id,
                sequence=sequence,
                mpnn_score=score,
            )
            for i, (sequence, score) in enumerate(parsed[:count])
        ]


_MPNN_SCORE = re.compile(r"score=([0-9.]+)")


def parse_mpnn_fasta(text: str) -> list[tuple[str, float]]:
    """Sequences and scores from a ProteinMPNN FASTA.

    The first record is the input sequence rather than a design, so it is
    skipped. Chain breaks are written as ``/`` and only the designed chain is
    kept — a sequence containing the target would be folded as a dimer of the
    wrong thing.
    """
    records: list[tuple[str, float]] = []
    header: str | None = None
    chunks: list[str] = []

    def flush() -> None:
        if header is None:
            return
        sequence = "".join(chunks).strip()
        if not sequence:
            return
        match = _MPNN_SCORE.search(header)
        # The input record has no 'score=' field, only 'T=.., sample=..' on
        # designs; records without a score are inputs and are dropped.
        if match is None:
            return
        designed = sequence.split("/")[0]
        records.append((designed, float(match.group(1))))

    for line in text.splitlines():
        line = line.strip()
        if line.startswith(">"):
            flush()
            header = line
            chunks = []
        elif line:
            chunks.append(line)
    flush()
    return records


# ---------------------------------------------------------------------------
# Stage 3: refolding
# ---------------------------------------------------------------------------


@dataclass
class Boltz2FoldingBackend:
    """Refold the designed sequence in complex with the target, with Boltz-2.

    Boltz-2 is the primary refolding model here because it predicts the complex
    directly and is MIT-licensed including weights, which avoids the AlphaFold 3
    terms SPEC.md rules out.
    """

    executable: str
    target_chain: str
    target_sequence: str
    device: str = "cuda"
    extra_args: Sequence[str] = ()
    timeout: int = DEFAULT_TIMEOUT
    use_msa_server: bool = True

    def predict_complex(
        self,
        *,
        design: SequenceResult,
        backbone: BackboneHandle,
        target: TargetSpec,
        out_path: Path,
    ) -> ComplexScores:
        work = out_path.parent / f"boltz_{design.design_id}"
        work.mkdir(parents=True, exist_ok=True)
        spec = work / f"{design.design_id}.yaml"
        spec.write_text(
            _boltz_yaml(
                binder_chain="B",
                binder_sequence=design.sequence,
                target_chain="A",
                target_sequence=self.target_sequence,
            ),
            encoding="utf-8",
        )
        command = [
            self.executable,
            "predict",
            str(spec),
            "--out_dir",
            str(work),
            "--output_format",
            "pdb",
            "--write_full_pae",
            "--diffusion_samples",
            "1",
            "--accelerator",
            "gpu" if self.device.startswith("cuda") else "cpu",
            *(["--use_msa_server"] if self.use_msa_server else []),
            *self.extra_args,
        ]
        _run(command, timeout=self.timeout)

        found = sorted(work.glob("**/predictions/**/*_model_0.pdb"))
        if not found:
            raise ToolError(f"Boltz-2 wrote no model for {design.design_id} under {work}")
        model_path = found[0]
        shutil.copy(model_path, out_path)

        confidence = _read_json(_sibling(model_path, "confidence", ".json"))
        pae_npz = _sibling(model_path, "pae", ".npz")
        scores = read_pdb(out_path)
        chain_index = _chain_index(scores)
        if pae_npz.exists():
            with np.load(pae_npz) as data:
                matrix = data[next(iter(data.files))]
            ipae = interface_pae_from_matrix(matrix, chain_index, "B", "A")
        else:
            raise ToolError(
                f"no PAE matrix at {pae_npz}; interface pAE is the anchor filter and cannot "
                "be inferred from the summary confidence file"
            )

        rmsd = kabsch_rmsd(
            read_pdb(backbone.path).ca_coords(
                _binder_chain(Path(backbone.path), target.target_chain)
            ),
            scores.ca_coords("B"),
        )
        return ComplexScores(
            plddt=_plddt_0_100(confidence),
            ptm=float(confidence.get("ptm", 0.0)),
            iptm=float(confidence.get("iptm", confidence.get("complex_iptm", 0.0))),
            interface_pae=float(ipae),
            binder_rmsd=float(rmsd),
            model="boltz2",
        )


def _plddt_0_100(confidence: Mapping[str, Any]) -> float:
    """pLDDT on the 0-100 scale the published thresholds use.

    Boltz reports it in [0, 1]. Rescaling by inspection is a guess that is only
    safe because the two scales cannot overlap in practice: a complex pLDDT of
    1.0 on the 0-100 scale would mean a total prediction failure, which the
    rest of the filters would reject anyway.
    """
    value = float(confidence.get("complex_plddt", confidence.get("plddt", 0.0)))
    return value * 100.0 if value <= 1.0 else value


def _boltz_yaml(
    *, binder_chain: str, binder_sequence: str, target_chain: str, target_sequence: str
) -> str:
    return (
        "version: 1\n"
        "sequences:\n"
        f"  - protein:\n      id: {target_chain}\n      sequence: {target_sequence}\n"
        f"  - protein:\n      id: {binder_chain}\n      sequence: {binder_sequence}\n"
    )


def _sibling(model_path: Path, prefix: str, suffix: str) -> Path:
    stem = model_path.stem
    return model_path.parent / f"{prefix}_{stem}{suffix}"


def _chain_index(structure: Any) -> list[str]:
    return [a.chain for a in structure.atoms if a.name == "CA"]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ToolError(f"expected confidence JSON at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class ESMFoldBackend:
    """Refolding with ESMFold, as the cross-check model.

    ESMFold folds a complex by joining chains with a glycine linker and a jump
    in residue index. SPEC.md requires one model's verdicts to be primary and
    the other's to be a cross-check, never mixed, so the model name is carried
    on every score and the analysis refuses to pool them.

    The work happens in ``scripts/esmfold_score.py``, run as a subprocess in
    whichever environment has ``esm`` installed, so this package does not take
    a torch dependency.
    """

    python_executable: str
    script_path: Path
    target_sequence: str
    device: str = "cuda"
    timeout: int = DEFAULT_TIMEOUT

    def predict_complex(
        self,
        *,
        design: SequenceResult,
        backbone: BackboneHandle,
        target: TargetSpec,
        out_path: Path,
    ) -> ComplexScores:
        command = [
            self.python_executable,
            str(self.script_path),
            "--binder",
            design.sequence,
            "--target",
            self.target_sequence,
            "--out-pdb",
            str(out_path),
            "--device",
            self.device,
        ]
        result = _run(command, timeout=self.timeout)
        try:
            payload = json.loads(result.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError) as exc:
            raise ToolError(f"esmfold_score.py did not emit JSON: {result.stdout[-500:]}") from exc

        rmsd = kabsch_rmsd(
            read_pdb(backbone.path).ca_coords(
                _binder_chain(Path(backbone.path), target.target_chain)
            ),
            read_pdb(out_path).ca_coords("B"),
        )
        return ComplexScores(
            plddt=float(payload["plddt"]),
            ptm=float(payload["ptm"]),
            iptm=float(payload["iptm"]),
            interface_pae=float(payload["interface_pae"]),
            binder_rmsd=float(rmsd),
            model="esmfold",
        )


# ---------------------------------------------------------------------------
# Stage 4: affinity
# ---------------------------------------------------------------------------


@dataclass
class UnavailableAffinityBackend:
    """Refuses rather than inventing a number.

    Boltz-2's affinity head is trained on protein–small-molecule data and its
    YAML ``affinity`` property expects a ligand binder; it does not cover a
    protein binder chain. Rather than return a plausible-looking float for a
    model that was not asked the question, ``score_affinity`` raises here and
    the arms leave ``score_affinity: false`` by default. The interface readouts
    (ipTM, interface pAE) carry the interface signal instead.

    Verify this against Boltz-2's current documentation before the write-up:
    if a protein-binder affinity path exists, replace this class rather than
    working around it.
    """

    reason: str = (
        "Boltz-2 affinity prediction targets protein-ligand complexes; no affinity model "
        "in this pipeline covers a de novo protein binder. Use ipTM and interface pAE, or "
        "wire in a dedicated protein-protein affinity predictor."
    )

    def score_affinity(self, *, design: SequenceResult, target: TargetSpec) -> AffinityScores:
        raise StageUnsupported(self.reason)


def build_subprocess_backends(config: RunConfig, *, seed: int) -> Backends:
    """Construct the real wrappers, failing loudly on a missing install."""
    python_executable = _python(config)
    rf_dir = _require_dir(
        config.backend.rfdiffusion_dir, what="RFdiffusion checkout", hint="rfdiffusion_dir"
    )
    mpnn_dir = _require_dir(
        config.backend.proteinmpnn_dir, what="ProteinMPNN checkout", hint="proteinmpnn_dir"
    )
    target_structure = read_pdb(config.target.pdb_path)
    target_sequence = target_structure.sequence(config.target.target_chain)
    if not target_sequence:
        raise ToolError(
            f"could not read a sequence for chain {config.target.target_chain!r} "
            f"from {config.target.pdb_path}"
        )
    extra = {k: list(v) for k, v in config.backend.extra_args.items()}

    diffusion = RFdiffusionBackend(
        install_dir=rf_dir,
        python_executable=python_executable,
        extra_args=extra.get("rfdiffusion", ()),
    )
    sequence = ProteinMPNNBackend(
        install_dir=mpnn_dir,
        python_executable=python_executable,
        target_chain=config.target.target_chain,
        seed=seed,
        extra_args=extra.get("proteinmpnn", ()),
    )
    if config.backend.folding_model == "boltz2":
        folding: Any = Boltz2FoldingBackend(
            executable=config.backend.boltz_executable,
            target_chain=config.target.target_chain,
            target_sequence=target_sequence,
            device=config.backend.device,
            extra_args=extra.get("boltz", ()),
        )
    else:
        folding = ESMFoldBackend(
            python_executable=python_executable,
            script_path=Path(__file__).resolve().parents[3] / "scripts" / "esmfold_score.py",
            target_sequence=target_sequence,
            device=config.backend.device,
        )

    return Backends(
        diffusion=diffusion,
        sequence=sequence,
        folding=folding,
        affinity=UnavailableAffinityBackend(),
        provenance={
            "kind": "subprocess",
            "seed": seed,
            "folding_model": config.backend.folding_model,
            "rfdiffusion_dir": str(rf_dir),
            "proteinmpnn_dir": str(mpnn_dir),
            "target_sequence_length": len(target_sequence),
            "affinity": "unsupported for protein binders in this pipeline",
        },
    )
