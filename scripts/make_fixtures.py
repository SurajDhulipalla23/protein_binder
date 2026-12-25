#!/usr/bin/env python3
"""Generate the committed test fixtures.

Writes a synthetic "target" and a synthetic reference complex (target plus a
bound chain) so that the simulated config runs out of the box and `pbd
hotspots` has something to derive hotspots from, with no download step.

**These are not real proteins.** They are CA-only geometric constructs with
glycine residue names. They exist to give the structure code, the hotspot
definition and the diversity clustering real files to work on. Nothing
biological should be read into them.

Run from the repository root:

    python scripts/make_fixtures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protein_binder.structure import Atom, Structure, write_pdb  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"


def _sheet(n_residues: int, *, chain: str, seed: int, start_resi: int = 1) -> Structure:
    """A compact pseudo-globular chain: a few antiparallel strands plus loops."""
    rng = np.random.default_rng(seed)
    coords: list[np.ndarray] = []
    per_strand = 12
    for i in range(n_residues):
        strand = i // per_strand
        along = i % per_strand
        direction = 1 if strand % 2 == 0 else -1
        base = np.array(
            [
                3.4 * (along if direction > 0 else per_strand - 1 - along),
                4.8 * strand,
                1.6 * np.sin(i * 0.9),
            ]
        )
        coords.append(base + rng.normal(scale=0.25, size=3))

    atoms = tuple(
        Atom(
            chain=chain,
            resi=start_resi + i,
            icode=" ",
            resname="GLY",
            name="CA",
            element="C",
            xyz=(float(c[0]), float(c[1]), float(c[2])),
        )
        for i, c in enumerate(coords)
    )
    return Structure(atoms=atoms)


def _docked_binder(target: Structure, *, chain: str, n_residues: int, seed: int) -> Structure:
    """A short helix placed against one face of the target.

    Positioned so a 5 A contact cutoff picks out a contiguous patch of target
    residues, which is what the hotspot definition is meant to find.
    """
    rng = np.random.default_rng(seed)
    target_xyz = np.asarray([a.xyz for a in target.atoms])
    centre = target_xyz.mean(axis=0)
    # Sit above the +z face, running along y so the contact patch crosses
    # several strands rather than tracking a single one.
    rise = 1.5
    anchor = np.array(
        [centre[0], centre[1] - rise * n_residues / 2.0, target_xyz[:, 2].max() + 5.5]
    )

    coords = []
    for i in range(n_residues):
        angle = np.deg2rad(100.0) * i
        coords.append(
            anchor
            + np.array([2.3 * np.cos(angle), rise * i, 2.3 * np.sin(angle)])
            + rng.normal(scale=0.2, size=3)
        )
    atoms = tuple(
        Atom(
            chain=chain,
            resi=i + 1,
            icode=" ",
            resname="GLY",
            name="CA",
            element="C",
            xyz=(float(c[0]), float(c[1]), float(c[2])),
        )
        for i, c in enumerate(coords)
    )
    return Structure(atoms=atoms)


def main() -> int:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    target = _sheet(96, chain="A", seed=7, start_resi=401)
    binder = _docked_binder(target, chain="B", n_residues=24, seed=11)

    target_path = write_pdb(target, FIXTURES / "synthetic_target.pdb")
    complex_path = write_pdb(
        Structure(atoms=target.atoms + binder.atoms),
        FIXTURES / "synthetic_reference_complex.pdb",
    )
    print(f"wrote {target_path.relative_to(ROOT)} ({len(target.atoms)} CA, chain A)")
    print(f"wrote {complex_path.relative_to(ROOT)} (chains A + B)")

    from protein_binder.hotspots import define_hotspots

    definition = define_hotspots(
        complex_path, target_chain="A", binder_chain="B", cutoff=8.0, max_residues=6
    )
    print(f"contacts within 8.0 A: {definition.n_contacts_found}")
    print(definition.to_yaml_fragment())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
