"""Hotspot definition.

SPEC.md requires the hotspots to be derived from a reference complex and the
derivation recorded, so these tests check the provenance as much as the residue
list: an unrecorded hotspot choice is the thing this module exists to prevent.
"""

from __future__ import annotations

import json

import pytest

from protein_binder.hotspots import define_hotspots, parse_residue_key, write_definition
from protein_binder.structure import contact_counts, read_pdb


def test_hotspots_come_from_contacts_and_record_their_provenance(synthetic_complex):
    definition = define_hotspots(synthetic_complex, target_chain="A", binder_chain="B", cutoff=8.0)
    assert definition.residues
    assert all(r.startswith("A") for r in definition.residues)
    assert definition.cutoff_angstrom == 8.0
    assert definition.binder_chain == "B"
    assert len(definition.reference_sha256) == 64
    assert definition.selected == "all contacts"


def test_a_tighter_cutoff_selects_fewer_residues(synthetic_complex):
    wide = define_hotspots(synthetic_complex, target_chain="A", binder_chain="B", cutoff=9.0)
    tight = define_hotspots(synthetic_complex, target_chain="A", binder_chain="B", cutoff=6.0)
    assert len(tight.residues) < len(wide.residues)
    assert set(tight.residues) <= set(wide.residues)


def test_truncation_is_recorded_rather_than_silent(synthetic_complex):
    definition = define_hotspots(
        synthetic_complex, target_chain="A", binder_chain="B", cutoff=8.0, max_residues=3
    )
    assert len(definition.residues) == 3
    assert "most buried of" in definition.selected
    assert definition.n_contacts_found > 3
    # The per-residue burial counts are recorded, so the ranking is auditable.
    assert all(f"{residue}=" in definition.selected for residue in definition.residues)


def test_truncation_keeps_the_buried_core_not_the_lowest_residue_numbers(synthetic_complex):
    """The whole reason the selection rule is burial-ranked.

    Taking the lowest-numbered contacts picks whichever end of the chain the
    interface starts at. On NiV-G that was A238-A242 — the rim — where ranking
    by burial recovers Y389/W504/Q530, the residues published descriptions of
    the ephrin-B2 interface centre on.
    """
    structure = read_pdb(synthetic_complex)
    counts = contact_counts(structure, chain="A", partner_chain="B", cutoff=8.0)
    definition = define_hotspots(
        synthetic_complex, target_chain="A", binder_chain="B", cutoff=8.0, max_residues=3
    )
    chosen = set(definition.residues)
    best_possible = {key for key, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:3]}
    assert chosen == best_possible

    all_contacts = sorted(counts, key=lambda k: int(k[1:]))
    if set(all_contacts[:3]) != best_possible:
        # The two rules genuinely disagree on this fixture, which is the case
        # worth pinning: the new rule must not be the old one in disguise.
        assert chosen != set(all_contacts[:3])


def test_the_definition_is_deterministic(synthetic_complex):
    first = define_hotspots(synthetic_complex, target_chain="A", binder_chain="B", cutoff=8.0)
    second = define_hotspots(synthetic_complex, target_chain="A", binder_chain="B", cutoff=8.0)
    assert first == second


def test_residues_are_sorted_by_chain_then_number(synthetic_complex):
    definition = define_hotspots(synthetic_complex, target_chain="A", binder_chain="B", cutoff=8.0)
    numbers = [parse_residue_key(r)[1] for r in definition.residues]
    assert numbers == sorted(numbers)


def test_the_yaml_fragment_carries_the_derivation(synthetic_complex):
    definition = define_hotspots(
        synthetic_complex, target_chain="A", binder_chain="B", cutoff=5.0, max_residues=4
    )
    fragment = definition.to_yaml_fragment()
    assert "hotspots: [" in fragment
    assert "pbd hotspots" in fragment
    assert definition.reference_sha256[:12] in fragment
    assert "5.0 A" in fragment


def test_writing_the_definition_produces_reloadable_json(synthetic_complex, tmp_path):
    definition = define_hotspots(synthetic_complex, target_chain="A", binder_chain="B", cutoff=8.0)
    path = write_definition(definition, tmp_path / "nested" / "hotspots.json")
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    assert reloaded["residues"] == list(definition.residues)
    assert reloaded["reference_sha256"] == definition.reference_sha256


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("A451", ("A", 451, "")),
        ("B1", ("B", 1, "")),
        ("A451A", ("A", 451, "A")),
        (" A451 ", ("A", 451, "")),
    ],
)
def test_residue_keys_parse(key, expected):
    assert parse_residue_key(key) == expected


@pytest.mark.parametrize("key", ["", "A", "AB"])
def test_malformed_residue_keys_are_rejected(key):
    with pytest.raises(ValueError):
        parse_residue_key(key)


def test_a_bare_number_parses_as_a_numeric_chain_rather_than_raising():
    """PDB chain ids may be digits, so "451" is chain 4 residue 51, not an error.

    A residue number with its chain omitted cannot be told apart from a numeric
    chain, which is why hotspot sets are validated against the target's
    declared set rather than against this parse.
    """
    assert parse_residue_key("451") == ("4", 51, "")


def test_a_missing_binder_chain_fails_loudly(synthetic_target):
    with pytest.raises(ValueError, match="partner chain"):
        define_hotspots(synthetic_target, target_chain="A", binder_chain="B")
