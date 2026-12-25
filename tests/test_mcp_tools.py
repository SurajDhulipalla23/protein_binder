"""The six tools, through ToolSession.

The server's contract has three parts worth pinning down: handles and numbers
go out but never coordinates, the budget is enforced on every call, and a bad
argument produces a message an agent can act on rather than a traceback.
"""

from __future__ import annotations

import json

import pytest

from helpers import make_config
from protein_binder.mcp_server import ToolError, ToolSession


@pytest.fixture
def session(config, tmp_path) -> ToolSession:
    return ToolSession(config=config, seed=0, base_dir=tmp_path / "runs")


def _one_design(session: ToolSession) -> tuple[str, str]:
    backbones = session.diffuse_backbones(count=1)
    backbone_id = backbones["backbones"][0]["backbone_id"]
    sequences = session.design_sequences(backbone_id=backbone_id, count=1)
    return backbone_id, sequences["sequences"][0]["design_id"]


def test_the_full_loop_runs_through_the_tools(session):
    _, design_id = _one_design(session)
    scores = session.predict_complex(design_ids=[design_id])
    assert scores["n_scored"] == 1
    (score,) = scores["scores"]
    assert set(score) == {
        "design_id",
        "backbone_id",
        "plddt",
        "ptm",
        "iptm",
        "interface_pae",
        "binder_rmsd",
        "model",
    }
    report = session.apply_filters()
    assert report["n_scored"] == 1
    summary = session.get_run_summary()
    assert summary["n_designs"] == 1
    assert summary["budget"]["remaining_seconds"] < session.config.budget_seconds


def test_no_tool_returns_coordinates(session):
    """The constraint the whole tool surface exists to respect."""
    backbone_id, design_id = _one_design(session)
    payloads = [
        session.diffuse_backbones(count=1),
        session.design_sequences(backbone_id=backbone_id, count=1),
        session.predict_complex(design_ids=[design_id]),
        session.apply_filters(),
        session.get_run_summary(),
    ]
    for payload in payloads:
        text = json.dumps(payload)
        assert "ATOM" not in text
        # A handful of structure-sized payloads would exhaust the context; the
        # point of the design is that each response stays small.
        assert len(text) < 20_000, f"a tool returned {len(text)} characters"


def test_structures_are_written_to_disk_under_their_handles(session):
    backbone_id, design_id = _one_design(session)
    session.predict_complex(design_ids=[design_id])
    assert session.store is not None
    assert session.store.backbone_path(backbone_id).exists()
    assert session.store.prediction_path(design_id).exists()
    assert "ATOM" in session.store.backbone_path(backbone_id).read_text(encoding="utf-8")


def test_every_response_reports_the_remaining_budget(session):
    backbone_id, design_id = _one_design(session)
    for payload in (
        session.diffuse_backbones(count=1),
        session.design_sequences(backbone_id=backbone_id, count=1),
        session.predict_complex(design_ids=[design_id]),
        session.apply_filters(),
    ):
        assert "budget_remaining_s" in payload


def test_a_stage_that_cannot_be_paid_for_in_full_is_clipped_not_overspent(
    tmp_path, synthetic_target
):
    config = make_config(tmp_path, synthetic_target, budget_seconds=120.0)
    session = ToolSession(config=config, seed=0, base_dir=tmp_path / "runs")
    result = session.diffuse_backbones(count=8)
    assert result["produced"] < result["requested"]
    assert "clipped rather than overspending" in result["note"]
    assert result["budget_remaining_s"] >= 0


def test_a_stage_with_no_budget_left_is_refused_and_logged(tmp_path, synthetic_target):
    config = make_config(tmp_path, synthetic_target, budget_seconds=60.0)
    session = ToolSession(config=config, seed=0, base_dir=tmp_path / "runs")
    session.diffuse_backbones(count=1)
    refusal = session.diffuse_backbones(count=1)
    assert refusal["refused"] is True
    assert refusal["produced"] == 0
    assert session.store is not None
    reasons = [d.stated_reason for d in session.store.read_decisions()]
    assert any("refused" in r for r in reasons)


def test_an_unknown_backbone_names_what_is_known(session):
    session.diffuse_backbones(count=1)
    with pytest.raises(ToolError, match="unknown backbone"):
        session.design_sequences(backbone_id="not_a_backbone", count=1)


def test_hotspots_outside_the_declared_surface_are_refused(session):
    with pytest.raises(ToolError, match="not in the target's recorded hotspot set"):
        session.diffuse_backbones(count=1, hotspots=["Z999"])


def test_a_declared_subset_of_hotspots_is_allowed(session):
    declared = list(session.config.target.hotspots)[:2]
    result = session.diffuse_backbones(count=1, hotspots=declared)
    assert result["backbones"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"count": 0}, "count must be between"),
        ({"count": 999}, "count must be between"),
    ],
)
def test_out_of_range_arguments_are_refused_with_the_range(session, kwargs, message):
    with pytest.raises(ToolError, match=message):
        session.diffuse_backbones(**kwargs)


def test_too_many_predictions_in_one_call_are_refused(session):
    with pytest.raises(ToolError, match="the limit is"):
        session.predict_complex(design_ids=[f"d{i}" for i in range(200)])


def test_predicting_an_unknown_design_is_refused(session):
    with pytest.raises(ToolError, match="unknown design ids"):
        session.predict_complex(design_ids=["nope"])


def test_the_session_refuses_to_act_on_another_run(session):
    session.diffuse_backbones(count=1)
    with pytest.raises(ToolError, match="cannot act on"):
        session.get_run_summary(run_id="some-other-run")


def test_affinity_is_refused_by_the_real_backend_rather_than_invented(tmp_path, synthetic_target):
    """Boltz-2's affinity head does not cover a protein binder chain."""
    from protein_binder.backends.subprocess_backend import (
        StageUnsupported,
        UnavailableAffinityBackend,
    )
    from protein_binder.types import SequenceResult

    backend = UnavailableAffinityBackend()
    with pytest.raises(StageUnsupported, match="protein-ligand"):
        backend.score_affinity(
            design=SequenceResult(design_id="d", backbone_id="bb", sequence="AAA", mpnn_score=1.0),
            target=make_config(tmp_path, synthetic_target).target,
        )


def test_apply_filters_can_use_another_published_set_without_changing_the_run(session):
    _, design_id = _one_design(session)
    session.predict_complex(design_ids=[design_id])
    strict = session.apply_filters(threshold_set="default")
    loose = session.apply_filters(threshold_set="bennett_ipae")
    assert strict["threshold_set"] == "default"
    assert loose["threshold_set"] == "bennett_ipae"
    assert set(loose["per_filter"]) == {"interface_pae"}


def test_the_run_manifest_records_the_backend_and_accounting_mode(session):
    session.diffuse_backbones(count=1)
    assert session.store is not None
    manifest = session.store.read_manifest()
    assert manifest["arm"] == "mcp"
    assert manifest["backend"]["kind"] == "simulated"
    assert manifest["accounting_mode"] == "simulated"
