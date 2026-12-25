#!/usr/bin/env python3
"""Refold a binder-target complex with ESMFold and emit the scores as JSON.

Run as a subprocess by
:class:`protein_binder.backends.subprocess_backend.ESMFoldBackend`, in whatever
environment has ``esm`` and ``torch`` installed, so the main package stays free
of a torch dependency.

ESMFold folds a complex by joining the chains with a glycine linker and jumping
the residue index across the break. The chains come back as one continuous
chain, so this script relabels them: the target becomes chain A and the binder
chain B, and the linker residues are dropped.

ESMFold is the **cross-check** model, not the primary one. SPEC.md requires one
model's verdicts to be reported as primary and the other's as a cross-check,
never mixed; the `model` field on every score records which produced it.

Two things here are approximations and are called out rather than buried:

* **ipTM.** ESMFold reports pTM but not ipTM. This computes the TM-style score
  restricted to inter-chain residue pairs from the predicted aligned error,
  which is the same construction AlphaFold uses for ipTM but over ESMFold's own
  error estimate. It is not the same quantity AlphaFold-calibrated ipTM
  thresholds were set against. Treat an ESMFold ipTM as indicative and let the
  Boltz-2 verdict be primary.
* **The linker length.** 25 glycines is the commonly used default. A different
  linker changes the predicted interface; it is recorded in the output so a run
  can be reproduced.

Usage:
    python scripts/esmfold_score.py --binder SEQ --target SEQ --out-pdb out.pdb
"""

from __future__ import annotations

import argparse
import json
import sys

LINKER = "G" * 25


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binder", required=True, help="designed binder sequence")
    parser.add_argument("--target", required=True, help="target chain sequence")
    parser.add_argument("--out-pdb", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--linker", default=LINKER)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=128,
        help="ESMFold axial attention chunk size; lower it if the GPU runs out of memory",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        import torch
        from esm.pretrained import esmfold_v1
    except ImportError as exc:
        print(
            f"esmfold_score.py needs torch and esm installed in this environment: {exc}",
            file=sys.stderr,
        )
        return 2

    import numpy as np

    model = esmfold_v1()
    model = model.eval().to(args.device)
    model.set_chunk_size(args.chunk_size)

    # The ':' separator is ESMFold's own chain-break convention; it inserts the
    # linker and the residue-index jump itself.
    sequence = f"{args.target}:{args.binder}"
    with torch.no_grad():
        output = model.infer(sequence, chain_linker=args.linker)

    pdb_text = model.output_to_pdb(output)[0]
    with open(args.out_pdb, "w", encoding="utf-8") as handle:
        handle.write(_relabel_chains(pdb_text, len(args.target), len(args.binder)))

    plddt = output["plddt"]
    pae = output["predicted_aligned_error"][0].cpu().numpy()
    mean_plddt = (
        float(output["mean_plddt"][0].cpu())
        if "mean_plddt" in output
        else float(plddt[0, :, 1].mean().cpu())
    )

    n_target, n_binder = len(args.target), len(args.binder)
    chain_index = np.array(["A"] * n_target + ["B"] * n_binder)
    # The model returns the linker residues too; drop them before any
    # chain-aware reduction, or the interface number is diluted by a stretch of
    # glycines that is not part of either protein.
    keep = _residue_mask(pae.shape[0], n_target, n_binder, len(args.linker))
    pae = pae[np.ix_(keep, keep)]
    if pae.shape[0] != len(chain_index):
        raise SystemExit(
            f"after dropping the linker the PAE is {pae.shape[0]} residues but the two "
            f"chains are {len(chain_index)}; check the linker length"
        )

    binder = chain_index == "B"
    target = chain_index == "A"
    block_a = pae[np.ix_(binder, target)]
    block_b = pae[np.ix_(target, binder)]
    interface_pae = float((block_a.sum() + block_b.sum()) / (block_a.size + block_b.size))

    print(
        json.dumps(
            {
                "plddt": mean_plddt,
                "ptm": float(output["ptm"][0].cpu()) if "ptm" in output else 0.0,
                "iptm": _interface_tm(pae, binder, target),
                "interface_pae": interface_pae,
                "model": "esmfold",
                "linker_length": len(args.linker),
                "iptm_note": "TM-style score over inter-chain pairs from ESMFold PAE; "
                "not AlphaFold-calibrated ipTM",
            }
        )
    )
    return 0


def _residue_mask(total: int, n_target: int, n_binder: int, linker_length: int):
    """Keep the two chains, drop the linker that sits between them."""
    import numpy as np

    mask = np.zeros(total, dtype=bool)
    mask[:n_target] = True
    start = n_target + linker_length
    mask[start : start + n_binder] = True
    return mask


def _interface_tm(pae, binder, target) -> float:
    """A TM-style score over inter-chain pairs only.

    Uses the standard TM normalisation ``1 / (1 + (e/d0)^2)`` with ``d0`` from
    the number of aligned residues, applied to the predicted aligned error
    rather than to a true distance. Approximate; see the module docstring.
    """
    import numpy as np

    n = int(binder.sum() + target.sum())
    d0 = 0.5 if n <= 15 else 1.24 * (n - 15) ** (1.0 / 3.0) - 1.8
    d0 = max(d0, 0.5)
    inter = np.concatenate(
        [pae[np.ix_(binder, target)].ravel(), pae[np.ix_(target, binder)].ravel()]
    )
    return float(np.mean(1.0 / (1.0 + (inter / d0) ** 2)))


def _relabel_chains(pdb_text: str, n_target: int, n_binder: int) -> str:
    """Split ESMFold's single output chain back into A (target) and B (binder).

    Residues are renumbered from 1 within each chain, and the linker is dropped,
    so the written file matches the chain labels the rest of the pipeline
    expects (``A`` target, ``B`` binder).
    """
    lines: list[str] = []
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            lines.append(line)
            continue
        resi = int(line[22:26])
        if resi <= n_target:
            chain, renumbered = "A", resi
        elif resi > n_target and resi <= n_target + n_binder:
            # ESMFold's own numbering already skips the linker when it jumps
            # the residue index; if a build does not, this branch drops it.
            chain, renumbered = "B", resi - n_target
        else:
            continue
        lines.append(f"{line[:21]}{chain}{renumbered:>4d}{line[26:]}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
