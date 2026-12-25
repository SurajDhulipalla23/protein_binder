"""Confirming an abandonment candidate by re-running the backbone.

The check spends compute the original run did not, so the two properties that
matter are that it reproduces the original backbone exactly and that its spend
stays out of the arm's ledger.
"""

from __future__ import annotations

import pytest

from protein_binder.analysis.counterfactual import rerun_backbone
from protein_binder.arms import run_arm
from protein_binder.runstore import RunStore


@pytest.fixture
def finished_run(config, tmp_path):
    return run_arm(config, arm="fixed", seed=0, base_dir=tmp_path / "runs")


def test_rerunning_a_backbone_reproduces_its_original_scores(finished_run, tmp_path):
    rounds = finished_run.store.read_rounds()
    backbone_id, original_best = next(
        iter(
            sorted(
                (
                    (bid, value)
                    for record in rounds
                    for bid, value in (record.get("best_by_backbone") or {}).items()
                ),
                key=lambda kv: kv[1],
            )
        )
    )
    result = rerun_backbone(finished_run.store, backbone_id, count=8)
    assert result.backbone_id == backbone_id
    assert result.n_designs == 8
    assert result.original_best_interface_pae == pytest.approx(original_best)
    # Same latent backbone, so the re-run lands in the same region rather than
    # drawing a fresh one.
    assert result.best_interface_pae == pytest.approx(original_best, abs=4.0)


def test_the_counterfactual_spend_is_recorded_outside_the_original_run(finished_run, tmp_path):
    before = finished_run.store.read_report()["budget"]["spent_seconds"]
    result = rerun_backbone(finished_run.store, _any_backbone(finished_run.store), count=4)
    after = finished_run.store.read_report()["budget"]["spent_seconds"]
    assert after == before, "the original run's ledger must not move"
    assert result.gpu_seconds > 0
    assert "Do not include in the primary metric" in result.to_dict()["note"]


def test_the_counterfactual_run_is_its_own_directory_marked_as_derived(finished_run, tmp_path):
    backbone_id = _any_backbone(finished_run.store)
    result = rerun_backbone(finished_run.store, backbone_id, count=4)
    store = RunStore.open(finished_run.store.root.parent / "counterfactuals", result.run_id)
    manifest = store.read_manifest()
    assert manifest["arm"] == "counterfactual"
    assert manifest["derived_from"] == finished_run.run_id
    assert manifest["policy"] == f"rerun-backbone:{backbone_id}"


def test_the_verdict_says_whether_the_abandonment_was_real(finished_run):
    result = rerun_backbone(finished_run.store, _any_backbone(finished_run.store), count=8)
    assert result.verdict.startswith(("confirmed:", "not confirmed:"))
    assert (result.n_passing > 0) == result.verdict.startswith("confirmed:")


def test_a_missing_backbone_structure_is_refused(finished_run):
    with pytest.raises(FileNotFoundError, match="no structure at"):
        rerun_backbone(finished_run.store, "bb_does_not_exist", count=2)


def test_a_run_without_a_manifest_cannot_be_rerun(tmp_path):
    store = RunStore.create(tmp_path, "bare")
    with pytest.raises(FileNotFoundError, match="no manifest"):
        rerun_backbone(store, "bb0", count=2)


def _any_backbone(store: RunStore) -> str:
    return sorted(p.stem for p in store.backbone_dir.glob("*.pdb"))[0]
