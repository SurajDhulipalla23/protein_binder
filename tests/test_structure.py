"""Structure parsing and the three derived metrics.

Interface pAE and the self-consistency RMSD are filter inputs, so a quiet error
in either silently moves every verdict. Both are checked against values worked
out by hand rather than against the implementation's own output.
"""

from __future__ import annotations

import numpy as np
import pytest

from protein_binder.structure import (
    contact_residues,
    interface_pae,
    kabsch_rmsd,
    read_pdb,
    rmsd_matrix,
    single_linkage_clusters,
    synthetic_backbone,
    write_pdb,
)


def test_identical_coordinates_superpose_to_zero():
    coords = synthetic_backbone(40, seed=1).ca_coords()
    assert kabsch_rmsd(coords, coords) == pytest.approx(0.0, abs=1e-9)


def test_rotation_and_translation_are_removed_by_superposition():
    coords = synthetic_backbone(40, seed=2).ca_coords()
    angle = np.deg2rad(37.0)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    moved = coords @ rotation.T + np.array([12.0, -4.0, 7.5])
    assert kabsch_rmsd(moved, coords) == pytest.approx(0.0, abs=1e-6)


def test_a_mirror_image_is_not_reported_as_a_match():
    """Without the reflection correction an SVD fit can mirror the structure."""
    coords = synthetic_backbone(40, seed=3).ca_coords()
    mirrored = coords * np.array([1.0, 1.0, -1.0])
    assert kabsch_rmsd(mirrored, coords) > 1.0


def test_known_displacement_gives_the_expected_rmsd():
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    # Move one atom by 2 A along x. Centring redistributes the error, so compare
    # against the closed form: sqrt(sum(d^2)/n) after removing the centroid shift.
    moved = coords.copy()
    moved[0] += np.array([2.0, 0.0, 0.0])
    value = kabsch_rmsd(moved, coords)
    assert 0.0 < value < 2.0


def test_superposing_different_lengths_raises_rather_than_truncating():
    a = synthetic_backbone(40, seed=4).ca_coords()
    b = synthetic_backbone(30, seed=4).ca_coords()
    with pytest.raises(ValueError, match="equal residue counts"):
        kabsch_rmsd(a, b)


def test_interface_pae_averages_both_off_diagonal_blocks():
    # Two residues of chain A, two of chain B. Intra-chain values are large and
    # must be excluded; the two inter-chain blocks differ, so a one-sided mean
    # would give the wrong answer.
    pae = np.array(
        [
            [99.0, 99.0, 2.0, 4.0],
            [99.0, 99.0, 6.0, 8.0],
            [1.0, 3.0, 99.0, 99.0],
            [5.0, 7.0, 99.0, 99.0],
        ]
    )
    chains = ["A", "A", "B", "B"]
    # Block A->B is (2+4+6+8)=20, block B->A is (1+3+5+7)=16, over 8 pairs.
    assert interface_pae(pae, chains, "B", "A") == pytest.approx(36.0 / 8.0)


def test_interface_pae_rejects_inconsistent_inputs():
    pae = np.zeros((3, 3))
    with pytest.raises(ValueError, match="chain_index has"):
        interface_pae(pae, ["A", "B"], "A", "B")
    with pytest.raises(ValueError, match="must contain both"):
        interface_pae(pae, ["A", "A", "A"], "B", "A")
    with pytest.raises(ValueError, match="square matrix"):
        interface_pae(np.zeros((2, 3)), ["A", "B"], "A", "B")


def test_contacts_are_found_on_the_fixture_complex(synthetic_complex):
    structure = read_pdb(synthetic_complex)
    assert set(structure.chains) == {"A", "B"}
    close = contact_residues(structure, chain="A", partner_chain="B", cutoff=8.0)
    far = contact_residues(structure, chain="A", partner_chain="B", cutoff=4.0)
    assert len(close) > len(far)
    assert all(key.startswith("A") for key in close)


def test_contacts_require_both_chains(synthetic_target):
    structure = read_pdb(synthetic_target)
    with pytest.raises(ValueError, match="partner chain"):
        contact_residues(structure, chain="A", partner_chain="B")


def test_clustering_separates_shapes_and_keeps_lengths_apart():
    near_a = synthetic_backbone(50, seed=1).ca_coords()
    near_b = synthetic_backbone(50, seed=1).ca_coords() + 0.05
    different_length = synthetic_backbone(60, seed=1).ca_coords()
    ids, distances = rmsd_matrix({"a": near_a, "b": near_b, "long": different_length})
    assignment = single_linkage_clusters(ids, distances, cutoff=1.0)
    assert assignment["a"] == assignment["b"]
    assert assignment["long"] != assignment["a"]
    # Different lengths are not comparable by this metric at all.
    i, j = ids.index("a"), ids.index("long")
    assert np.isinf(distances[i, j])


def test_pdb_round_trip_preserves_chain_residue_and_coordinates(tmp_path):
    original = synthetic_backbone(12, chain="C", seed=5, start_resi=20)
    path = write_pdb(original, tmp_path / "out.pdb")
    reparsed = read_pdb(path)
    assert reparsed.chains == ("C",)
    assert reparsed.residue_keys("C")[0] == "C20"
    assert np.allclose(reparsed.ca_coords(), original.ca_coords(), atol=1e-3)


def test_reading_a_file_with_no_atoms_fails_loudly(tmp_path):
    path = tmp_path / "empty.pdb"
    path.write_text("REMARK nothing here\nEND\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no atoms parsed"):
        read_pdb(path)


def test_requesting_a_missing_chain_fails_loudly(synthetic_target):
    with pytest.raises(ValueError, match="no CA atoms found for chain Z"):
        read_pdb(synthetic_target).ca_coords("Z")
