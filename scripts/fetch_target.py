#!/usr/bin/env python3
"""Fetch and prepare the real target: Nipah virus glycoprotein G (NiV-G).

Downloads 2VSM from the RCSB PDB, checks it against a recorded sha256, splits
out the two structures the pipeline needs, and re-derives the hotspots. Run it
before the first real run:

    python scripts/fetch_target.py

Why a script rather than committed structures: the prepared files are a few
hundred kilobytes of coordinates that RCSB already serves, and `.gitignore`
keeps `*.pdb` out of the repository for that reason. What *is* committed is
everything needed to reproduce them byte for byte — the accession, the
checksum, the preparation rules below, and the resulting hotspot definition in
`data/nipah_g_hotspots.json`. If RCSB ever re-releases 2VSM the checksum fails
loudly instead of the pipeline silently running against a different structure.

**2VSM is the receptor complex, not a designed-binder complex.** Chain B is
ephrin-B2, NiV-G's natural host receptor, which is what makes it usable as a
reference: it marks the receptor-binding site with a real, measured interface
rather than a predicted one. It is not itself a mini-binder, and nothing here
claims the designed binders should resemble it.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from protein_binder.hotspots import define_hotspots, parse_residue_key, write_definition  # noqa: E402
from protein_binder.structure import Structure, read_pdb, write_pdb  # noqa: E402

PDB_ID = "2VSM"
URL = f"https://files.rcsb.org/download/{PDB_ID}.pdb"

# sha256 of the file RCSB served on 2026-12-24, and of the two prepared files
# derived from it. A mismatch means either RCSB re-released the entry or the
# preparation rules changed; re-derive the hotspots and update these together
# rather than deleting the check.
EXPECTED_SHA256 = {
    "2vsm.pdb": "7d18960742feb96600e345aa3436e56b3203e2893147160e593d8a82dff60e23",
    "nipah_g_reference_complex.pdb": (
        "c1791f003544c1cc5a2d952e31b1d0511c62cb7ed06efce321dffc00a355baca"
    ),
    "nipah_g_target.pdb": ("6864c99e27906cd2cfede8654feda81b8bfbd9f029beda99413f1f833c9f3f0d"),
}

TARGET_CHAIN = "A"  # NiV-G, beta-propeller ephrin-binding domain, residues 188-602
BINDER_CHAIN = "B"  # ephrin-B2 receptor-binding domain, residues 28-165

# Hotspots are re-derived, not hard-coded; this is the assertion that the
# derivation still produces what the committed config says it does.
EXPECTED_HOTSPOTS = ("A389", "A490", "A504", "A530", "A559", "A581")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(path: Path, problems: list[str]) -> None:
    """Compare a file against its recorded checksum, collecting any mismatch."""
    expected = EXPECTED_SHA256.get(path.name)
    actual = sha256(path)
    if expected is None:
        print(f"  {path.name}: sha256 {actual} (not recorded)")
        return
    if actual == expected:
        print(f"  {path.name}: sha256 ok")
        return
    problems.append(f"{path.name}\n    expected {expected}\n    actual   {actual}")


def crop_to_hotspots(
    structure: Structure, hotspots: tuple[str, ...], *, radius: float
) -> Structure:
    """Keep whole residues with any atom within ``radius`` of any hotspot residue.

    Refolding a ~500-residue complex dominates the round cost (76% of it, per
    `pbd preflight`), and the budget then buys too few designs to separate the
    arms from seed noise. Cropping the target to the epitope neighbourhood is
    the standard way to buy that back — RFdiffusion's own PPI examples trim
    targets this way.

    What it costs is stated in docs/target.md and is not nothing: the cropped
    target is a fragment of a beta-propeller, so a refolding model asked to
    fold it in isolation is being asked about a structure that does not exist
    on its own. Use it for the compute-bound comparison between arms, and
    re-score the surviving designs against the full domain.
    """
    hot = {(parse_residue_key(h)[0], parse_residue_key(h)[1]) for h in hotspots}
    hot_xyz = np.asarray(
        [a.xyz for a in structure.atoms if (a.chain, a.resi) in hot and a.is_polymer],
        dtype=float,
    )
    if not len(hot_xyz):
        raise SystemExit(f"none of the hotspots {hotspots} were found in {structure.path}")

    by_residue: dict[tuple[str, int], list] = {}
    for atom in structure.atoms:
        if atom.is_polymer:
            by_residue.setdefault((atom.chain, atom.resi), []).append(atom)

    kept = []
    for atoms in by_residue.values():
        xyz = np.asarray([a.xyz for a in atoms], dtype=float)
        deltas = xyz[:, None, :] - hot_xyz[None, :, :]
        if np.sqrt((deltas**2).sum(axis=-1)).min() <= radius:
            kept.extend(atoms)
    if not kept:
        raise SystemExit(f"crop radius {radius} A kept nothing")
    # Back into file order, so the written PDB reads like the original.
    order = {id(a): i for i, a in enumerate(structure.atoms)}
    kept.sort(key=lambda a: order[id(a)])
    return Structure(atoms=tuple(kept), path=structure.path)


def polymer_chains(structure: Structure, chains: tuple[str, ...]) -> Structure:
    """Keep only amino-acid residues of the named chains.

    2VSM assigns 705 waters, 56 N-acetylglucosamines and 4 isopropanols to
    chains A and B. Several sit in the ephrin-B2 interface. They are stripped
    here so that neither RFdiffusion nor the hotspot derivation sees a water as
    part of the target surface.
    """
    kept = tuple(a for a in structure.atoms if a.chain in chains and a.is_polymer)
    if not kept:
        raise SystemExit(f"no polymer atoms found in chains {chains} of {structure.path}")
    return Structure(atoms=kept, path=structure.path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO / "data")
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--max-residues", type=int, default=6)
    parser.add_argument(
        "--force-download", action="store_true", help="re-download even if the file is present"
    )
    parser.add_argument(
        "--crop-radius",
        type=float,
        default=12.0,
        help=(
            "also write a target cropped to residues within this many angstroms of a "
            "hotspot. Set to 0 to skip. See docs/target.md for the trade-off."
        ),
    )
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    raw = args.data_dir / f"{PDB_ID.lower()}.pdb"

    if args.force_download or not raw.exists():
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL, timeout=60) as response:
            raw.write_bytes(response.read())
    else:
        print(f"using existing {raw}")

    complex_path = args.data_dir / "nipah_g_reference_complex.pdb"
    target_path = args.data_dir / "nipah_g_target.pdb"

    problems: list[str] = []
    print("checksums:")
    check(raw, problems)

    structure = read_pdb(raw)
    write_pdb(polymer_chains(structure, (TARGET_CHAIN, BINDER_CHAIN)), complex_path)
    write_pdb(polymer_chains(structure, (TARGET_CHAIN,)), target_path)
    n_target = len(read_pdb(target_path).ca_coords(TARGET_CHAIN))
    print(f"wrote {complex_path.name} (chains {TARGET_CHAIN}+{BINDER_CHAIN}, polymer only)")
    print(f"wrote {target_path.name} ({n_target} residues, chain {TARGET_CHAIN})")

    check(complex_path, problems)
    check(target_path, problems)
    if problems:
        print(file=sys.stderr)
        print("checksum mismatch:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        print(
            "\nThe structure this pipeline would run against is not the one the committed "
            "hotspots were derived from. Re-derive them and update EXPECTED_SHA256 and "
            "configs/nipah_g.yaml together.",
            file=sys.stderr,
        )
        return 1

    definition = define_hotspots(
        complex_path,
        target_chain=TARGET_CHAIN,
        binder_chain=BINDER_CHAIN,
        cutoff=args.cutoff,
        max_residues=args.max_residues,
    )
    out = write_definition(definition, args.data_dir / "nipah_g_hotspots.json")
    print(f"wrote {out.name}")
    print()
    print(definition.to_yaml_fragment())

    if definition.residues != EXPECTED_HOTSPOTS:
        print(
            f"WARNING: derived hotspots {definition.residues} differ from the committed "
            f"{EXPECTED_HOTSPOTS}. configs/nipah_g.yaml is now stale — do not run until the "
            "difference is understood and both are updated together.",
            file=sys.stderr,
        )
        return 1

    if args.crop_radius > 0:
        cropped = crop_to_hotspots(
            polymer_chains(structure, (TARGET_CHAIN,)),
            definition.residues,
            radius=args.crop_radius,
        )
        cropped_path = args.data_dir / "nipah_g_target_cropped.pdb"
        write_pdb(cropped, cropped_path)
        n_cropped = len(read_pdb(cropped_path).ca_coords(TARGET_CHAIN))
        print(
            f"wrote {cropped_path.name} ({n_cropped} of {n_target} residues, "
            f"within {args.crop_radius:g} A of a hotspot)"
        )
        missing = set(definition.residues) - {
            a.residue_key for a in cropped.atoms if a.name == "CA"
        }
        if missing:
            print(f"WARNING: cropped target is missing hotspots {sorted(missing)}", file=sys.stderr)
            return 1

    print("hotspots match configs/nipah_g.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
