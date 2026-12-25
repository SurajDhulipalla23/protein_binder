"""Minimal structure handling: PDB parsing, superposition, interface metrics.

Deliberately dependency-light — numpy only. The pipeline needs four things from
structures and nothing else: CA coordinates per chain, a Kabsch superposition
for the self-consistency RMSD, residue-level contacts for hotspot definition,
and a chain-aware reduction of a PAE matrix to a single interface number. A
full structure library would be a heavier dependency than those four jobs are
worth, and each is small enough to test directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
    "SEC": "U",
    "PYL": "O",
}


@dataclass(frozen=True)
class Atom:
    chain: str
    resi: int
    icode: str
    resname: str
    name: str
    element: str
    xyz: tuple[float, float, float]

    @property
    def residue_key(self) -> str:
        """``<chain><resi><icode>``, the token used for hotspots."""
        return f"{self.chain}{self.resi}{self.icode.strip()}"

    @property
    def is_polymer(self) -> bool:
        """True for an amino-acid residue, false for solvent, ions and ligands.

        Crystal structures assign waters, glycans and buffer components to the
        polymer chain they sit nearest, so ``chain == "A"`` is not the same
        question as "part of the protein". Interface work has to ask the second
        one: a water bridging two chains is within contact distance of both and
        would otherwise be reported as an interface residue.
        """
        return self.resname in THREE_TO_ONE


@dataclass(frozen=True)
class Structure:
    atoms: tuple[Atom, ...]
    path: str | None = None

    @property
    def chains(self) -> tuple[str, ...]:
        seen: list[str] = []
        for atom in self.atoms:
            if atom.chain not in seen:
                seen.append(atom.chain)
        return tuple(seen)

    def chain_atoms(self, chain: str) -> tuple[Atom, ...]:
        return tuple(a for a in self.atoms if a.chain == chain)

    def ca_coords(self, chain: str | None = None) -> np.ndarray:
        """CA coordinates, in file order, as an ``(n, 3)`` array."""
        atoms = [a for a in self.atoms if a.name == "CA" and (chain is None or a.chain == chain)]
        if not atoms:
            where = f" for chain {chain}" if chain else ""
            raise ValueError(f"no CA atoms found{where} in {self.path or '<structure>'}")
        return np.asarray([a.xyz for a in atoms], dtype=float)

    def sequence(self, chain: str) -> str:
        return "".join(
            THREE_TO_ONE.get(a.resname, "X")
            for a in self.atoms
            if a.chain == chain and a.name == "CA"
        )

    def residue_keys(self, chain: str) -> tuple[str, ...]:
        return tuple(a.residue_key for a in self.atoms if a.chain == chain and a.name == "CA")


def read_pdb(path: str | Path, *, heavy_only: bool = False) -> Structure:
    """Parse ATOM/HETATM records from a PDB file.

    Only the first model of a multi-model file is read; alternate locations
    other than the first are dropped. Hydrogens are optional via ``heavy_only``.
    """
    path = Path(path)
    atoms: list[Atom] = []
    seen_altloc: set[tuple[str, int, str, str]] = set()
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            record = line[:6]
            if record == "ENDMDL":
                break
            if record not in ("ATOM  ", "HETATM"):
                continue
            name = line[12:16].strip()
            altloc = line[16]
            resname = line[17:20].strip()
            chain = line[21].strip() or "A"
            try:
                resi = int(line[22:26])
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            except ValueError:
                continue
            icode = line[26]
            element = (line[76:78].strip() or name[:1]).upper()
            if heavy_only and element == "H":
                continue
            key = (chain, resi, icode, name)
            if altloc not in (" ", "A"):
                continue
            if key in seen_altloc:
                continue
            seen_altloc.add(key)
            atoms.append(
                Atom(
                    chain=chain,
                    resi=resi,
                    icode=icode,
                    resname=resname,
                    name=name,
                    element=element,
                    xyz=(x, y, z),
                )
            )
    if not atoms:
        raise ValueError(f"no atoms parsed from {path}")
    return Structure(atoms=tuple(atoms), path=str(path))


def write_pdb(structure: Structure, path: str | Path) -> Path:
    """Write a structure back out. Used by the simulated backend and tests."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for serial, atom in enumerate(structure.atoms, start=1):
        x, y, z = atom.xyz
        lines.append(
            f"ATOM  {serial:>5d} {atom.name:<4s}{' '}{atom.resname:>3s} "
            f"{atom.chain:>1s}{atom.resi:>4d}{atom.icode or ' '}   "
            f"{x:>8.3f}{y:>8.3f}{z:>8.3f}{1.0:>6.2f}{0.0:>6.2f}"
            f"{'':>10s}{atom.element:>2s}"
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    """CA RMSD after optimal superposition.

    This is the self-consistency metric: the designed backbone superposed onto
    the same chain as refolded. Both arrays must be the same length and in
    corresponding residue order; a length mismatch means the comparison is not
    the one the filter intends, so it raises rather than truncating.
    """
    mobile = np.asarray(mobile, dtype=float)
    target = np.asarray(target, dtype=float)
    if mobile.shape != target.shape:
        raise ValueError(
            f"cannot superpose {mobile.shape} onto {target.shape}: "
            "the designed and refolded binder must have equal residue counts"
        )
    if mobile.ndim != 2 or mobile.shape[1] != 3:
        raise ValueError("coordinates must have shape (n, 3)")
    if len(mobile) == 0:
        raise ValueError("cannot superpose zero residues")

    mobile_c = mobile - mobile.mean(axis=0)
    target_c = target - target.mean(axis=0)
    covariance = mobile_c.T @ target_c
    u, _, vt = np.linalg.svd(covariance)
    # Reflection correction: a naive SVD rotation can mirror the structure,
    # which would report a low RMSD for a mirror image of the design.
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    correction = np.diag([1.0, 1.0, sign])
    rotation = vt.T @ correction @ u.T
    aligned = mobile_c @ rotation.T
    diff = aligned - target_c
    return float(np.sqrt((diff**2).sum() / len(mobile)))


def interface_pae(
    pae: np.ndarray, chain_index: Sequence[str], binder_chain: str, target_chain: str
) -> float:
    """Mean PAE over inter-chain residue pairs, both directions.

    A PAE matrix is asymmetric: ``pae[i, j]`` is the expected error in residue
    *j* when the frame is aligned on residue *i*. The interface number averages
    both off-diagonal blocks so neither chain's frame dominates the verdict.
    """
    pae = np.asarray(pae, dtype=float)
    if pae.ndim != 2 or pae.shape[0] != pae.shape[1]:
        raise ValueError(f"PAE must be a square matrix, got shape {pae.shape}")
    if len(chain_index) != pae.shape[0]:
        raise ValueError(
            f"chain_index has {len(chain_index)} entries but PAE is {pae.shape[0]}x{pae.shape[0]}"
        )
    index = np.asarray(chain_index)
    binder = index == binder_chain
    target = index == target_chain
    if not binder.any() or not target.any():
        raise ValueError(
            f"chain_index must contain both {binder_chain!r} and {target_chain!r}; "
            f"found {sorted(set(chain_index))}"
        )
    block_a = pae[np.ix_(binder, target)]
    block_b = pae[np.ix_(target, binder)]
    return float((block_a.sum() + block_b.sum()) / (block_a.size + block_b.size))


def contact_counts(
    structure: Structure,
    *,
    chain: str,
    partner_chain: str,
    cutoff: float = 5.0,
    heavy_only: bool = True,
    polymer_only: bool = True,
) -> dict[str, int]:
    """Per-residue count of partner atoms within ``cutoff``.

    A cheap stand-in for buried surface area, used to rank interface residues
    when a crystal interface has more contacts than RFdiffusion should be given
    hotspots. A residue reaching deep into the partner has many partner atoms
    nearby; one clipping the rim of the epitope has one or two. Ranking by this
    picks the core of the interface, where taking the lowest residue numbers
    picks whichever end of the chain happens to come first.

    Not an SASA calculation, and not a substitute for one — it needs no
    dependency and the ranking it produces is recorded alongside the result.
    """
    own, distances = _interface_distances(
        structure,
        chain=chain,
        partner_chain=partner_chain,
        heavy_only=heavy_only,
        polymer_only=polymer_only,
    )
    per_atom = (distances <= cutoff).sum(axis=1)
    counts: dict[str, int] = {}
    for atom, n_near in zip(own, per_atom, strict=True):
        if n_near:
            counts[atom.residue_key] = counts.get(atom.residue_key, 0) + int(n_near)
    return counts


def contact_residues(
    structure: Structure,
    *,
    chain: str,
    partner_chain: str,
    cutoff: float = 5.0,
    heavy_only: bool = True,
    polymer_only: bool = True,
) -> tuple[str, ...]:
    """Residues of ``chain`` with any atom within ``cutoff`` of ``partner_chain``.

    This is how hotspots are defined — by distance to a known binder's contacts
    rather than by eye, so the choice is reproducible and recorded.

    ``polymer_only`` drops solvent, ions, glycans and other heteroatoms from
    both chains, and defaults to true because a real crystal structure puts
    them *inside* the polymer chains. 2VSM, for instance, assigns 500 waters
    and 42 N-acetylglucosamines to chain A; several sit in the interface, and
    without this filter they are returned as interface residues of the target.
    """
    own, distances = _interface_distances(
        structure,
        chain=chain,
        partner_chain=partner_chain,
        heavy_only=heavy_only,
        polymer_only=polymer_only,
    )
    close = distances.min(axis=1) <= cutoff
    keys: list[str] = []
    for atom, is_close in zip(own, close, strict=True):
        if is_close and atom.residue_key not in keys:
            keys.append(atom.residue_key)
    return tuple(keys)


def _interface_distances(
    structure: Structure,
    *,
    chain: str,
    partner_chain: str,
    heavy_only: bool,
    polymer_only: bool,
) -> tuple[list[Atom], np.ndarray]:
    """``chain``'s selected atoms and their ``(n_own, n_partner)`` distance matrix."""

    def atoms_of(name: str) -> list[Atom]:
        return [
            a
            for a in structure.atoms
            if a.chain == name
            and (not heavy_only or a.element != "H")
            and (not polymer_only or a.is_polymer)
        ]

    own = atoms_of(chain)
    other = atoms_of(partner_chain)
    for label, name, selected in (("chain", chain, own), ("partner chain", partner_chain, other)):
        if selected:
            continue
        present = [a for a in structure.atoms if a.chain == name]
        where = structure.path or "<structure>"
        if present and polymer_only:
            kinds = sorted({a.resname for a in present})
            raise ValueError(
                f"{label} {name!r} in {where} has no amino-acid residues, only "
                f"{kinds[:6]}. It is a solvent or ligand chain, not a protein chain — "
                "check the chain id against the file's COMPND records."
            )
        raise ValueError(f"{label} {name!r} not found in {where}")

    own_xyz = np.asarray([a.xyz for a in own], dtype=float)
    other_xyz = np.asarray([a.xyz for a in other], dtype=float)
    # (n_own, n_other) pairwise distances. Targets here are a few hundred
    # residues, so the dense matrix is cheap and keeps the code obvious.
    deltas = own_xyz[:, None, :] - other_xyz[None, :, :]
    distances = np.sqrt((deltas**2).sum(axis=-1))
    return own, distances


def rmsd_matrix(coord_sets: Mapping[str, np.ndarray]) -> tuple[tuple[str, ...], np.ndarray]:
    """Pairwise superposed CA RMSD between backbones of equal length.

    Backbones of differing length are not comparable by this metric, so pairs
    with mismatched lengths are recorded as ``inf`` rather than being compared
    on a truncated subset — a truncated comparison would make two backbones of
    different length look similar whenever their first residues happen to agree.
    """
    ids = tuple(coord_sets)
    n = len(ids)
    out = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = coord_sets[ids[i]], coord_sets[ids[j]]
            value = kabsch_rmsd(a, b) if a.shape == b.shape else float("inf")
            out[i, j] = out[j, i] = value
    return ids, out


def single_linkage_clusters(
    ids: Sequence[str], distances: np.ndarray, cutoff: float
) -> dict[str, int]:
    """Cluster by single linkage under ``cutoff``. Returns id -> cluster index.

    Used for the diversity metric: how many distinct backbone clusters the
    passing designs come from.
    """
    if len(ids) != distances.shape[0]:
        raise ValueError("ids and distance matrix disagree in size")
    parent = list(range(len(ids)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if distances[i, j] <= cutoff:
                union(i, j)

    labels: dict[int, int] = {}
    out: dict[str, int] = {}
    for i, name in enumerate(ids):
        root = find(i)
        if root not in labels:
            labels[root] = len(labels)
        out[name] = labels[root]
    return out


def synthetic_backbone(
    length: int,
    *,
    chain: str = "B",
    seed: int = 0,
    start_resi: int = 1,
) -> Structure:
    """A plausible-looking CA-only helical bundle, for tests and the simulator.

    Not a physical model of anything. It exists so the simulated backend writes
    real files to disk with the right shape, and so the RMSD code has
    same-length structures to superpose.
    """
    rng = np.random.default_rng(seed)
    rise, radius, turn = 1.5, 2.3, np.deg2rad(100.0)
    coords = []
    for i in range(length):
        segment = i // max(length // 3, 1)
        offset = np.array([segment * 10.0, 0.0, 0.0])
        angle = turn * i
        coords.append(
            offset
            + np.array([radius * np.cos(angle), radius * np.sin(angle), rise * i])
            + rng.normal(scale=0.12, size=3)
        )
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


def perturb(structure: Structure, *, scale: float, seed: int = 0) -> Structure:
    """Displace every atom by gaussian noise. Simulates refold disagreement."""
    rng = np.random.default_rng(seed)
    atoms = []
    for atom in structure.atoms:
        delta = rng.normal(scale=scale, size=3)
        atoms.append(
            Atom(
                chain=atom.chain,
                resi=atom.resi,
                icode=atom.icode,
                resname=atom.resname,
                name=atom.name,
                element=atom.element,
                xyz=(
                    atom.xyz[0] + float(delta[0]),
                    atom.xyz[1] + float(delta[1]),
                    atom.xyz[2] + float(delta[2]),
                ),
            )
        )
    return Structure(atoms=tuple(atoms), path=structure.path)
