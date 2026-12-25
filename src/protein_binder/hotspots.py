"""Hotspot definition.

SPEC.md requires hotspots to be defined by distance to the residues a known
binder contacts in a crystal structure, not by eye, and requires the definition
to be recorded so the choice is reproducible. This module is that definition:
it takes a reference complex, a cutoff, and emits both the residue list and the
provenance record that goes into the repository alongside it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .structure import contact_counts, contact_residues, read_pdb


@dataclass(frozen=True)
class HotspotDefinition:
    """A hotspot set plus everything needed to re-derive it."""

    residues: tuple[str, ...]
    reference_complex: str
    reference_sha256: str
    target_chain: str
    binder_chain: str
    cutoff_angstrom: float
    heavy_atoms_only: bool
    n_contacts_found: int
    selected: str
    """How the final set was cut down from all contacts, if at all."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "residues": list(self.residues),
            "reference_complex": self.reference_complex,
            "reference_sha256": self.reference_sha256,
            "target_chain": self.target_chain,
            "binder_chain": self.binder_chain,
            "cutoff_angstrom": self.cutoff_angstrom,
            "heavy_atoms_only": self.heavy_atoms_only,
            "n_contacts_found": self.n_contacts_found,
            "selected": self.selected,
        }

    def to_yaml_fragment(self) -> str:
        """The block to paste into a target config."""
        quoted = ", ".join(f'"{r}"' for r in self.residues)
        return (
            f"# Derived by `pbd hotspots` from {Path(self.reference_complex).name} "
            f"(sha256 {self.reference_sha256[:12]}): residues of target chain "
            f"{self.target_chain} within {self.cutoff_angstrom} A of binder chain "
            f"{self.binder_chain}; {self.selected}.\n"
            f"hotspots: [{quoted}]\n"
        )


def define_hotspots(
    reference_complex: str | Path,
    *,
    target_chain: str,
    binder_chain: str,
    cutoff: float = 5.0,
    max_residues: int | None = None,
    heavy_only: bool = True,
) -> HotspotDefinition:
    """Hotspots = target residues contacting the reference binder.

    A crystal interface is usually far larger than the handful of hotspots
    RFdiffusion should be given — ephrin-B2 contacts 35 residues of NiV-G in
    2VSM — so ``max_residues`` cuts the set down. It keeps the most buried
    contacts, ranked by how many binder atoms each one sits within ``cutoff``
    of, and reports them in residue order.

    Ranking by burial rather than by residue number is the whole point. The
    lowest-numbered contacts are an arbitrary corner of the epitope: whichever
    end of the chain the interface happens to start at. The most buried ones
    are its core, which is what a hotspot is supposed to mean. The rule used is
    recorded in ``selected``, and ties are broken by residue order so the
    result does not depend on dictionary ordering.
    """
    path = Path(reference_complex)
    structure = read_pdb(path, heavy_only=heavy_only)
    contacts = contact_residues(
        structure,
        chain=target_chain,
        partner_chain=binder_chain,
        cutoff=cutoff,
        heavy_only=heavy_only,
    )
    ordered = _sort_residue_keys(contacts)
    if max_residues is not None and len(ordered) > max_residues:
        counts = contact_counts(
            structure,
            chain=target_chain,
            partner_chain=binder_chain,
            cutoff=cutoff,
            heavy_only=heavy_only,
        )
        ranked = sorted(
            ordered,
            key=lambda key: (-counts.get(key, 0), parse_residue_key(key)[1], key),
        )
        residues = tuple(_sort_residue_keys(ranked[:max_residues]))
        kept = ", ".join(f"{key}={counts.get(key, 0)}" for key in residues)
        selected = (
            f"{max_residues} most buried of {len(ordered)} contacts, ranked by binder "
            f"heavy atoms within {cutoff} A ({kept})"
        )
    else:
        residues = tuple(ordered)
        selected = "all contacts"

    return HotspotDefinition(
        residues=residues,
        reference_complex=str(path),
        reference_sha256=_sha256(path),
        target_chain=target_chain,
        binder_chain=binder_chain,
        cutoff_angstrom=cutoff,
        heavy_atoms_only=heavy_only,
        n_contacts_found=len(ordered),
        selected=selected,
    )


def write_definition(definition: HotspotDefinition, path: str | Path) -> Path:
    """Record the definition next to the config that uses it."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(definition.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out


def parse_residue_key(key: str) -> tuple[str, int, str]:
    """``"A451"`` -> ``("A", 451, "")``; insertion codes are kept.

    The first character is always the chain, because PDB chain ids may
    themselves be digits. So ``"451"`` parses as chain ``4``, residue 51 rather
    than raising — a residue number with its chain omitted is indistinguishable
    from a numeric chain. Hotspot sets are therefore validated against the
    target's declared set, not against this parse.
    """
    key = key.strip()
    if not key:
        raise ValueError("empty residue key")
    chain = key[0]
    rest = key[1:]
    digits = ""
    for char in rest:
        if char.isdigit() or (char == "-" and not digits):
            digits += char
        else:
            break
    if not digits:
        raise ValueError(f"residue key {key!r} has no residue number; expected e.g. 'A451'")
    return chain, int(digits), rest[len(digits) :]


def _sort_residue_keys(keys: Sequence[str]) -> list[str]:
    return sorted(keys, key=lambda k: (parse_residue_key(k)[0], parse_residue_key(k)[1], k))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()
