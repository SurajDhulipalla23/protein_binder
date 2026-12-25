"""The failure-mode detectors.

The taxonomy is the project's primary artifact, so each detector gets a log
crafted to contain exactly the pattern it is meant to find, plus a log that
looks similar but should not fire. A detector that fires on everything would
make the taxonomy worthless in the direction that is hardest to notice.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from helpers import design_with
from protein_binder.analysis.taxonomy import (
    DetectorSettings,
    FailureMode,
    classify_run,
    format_taxonomy_markdown,
    reads_scores,
)
from protein_binder.runstore import RunStore

THRESHOLDS = {"name": "default", "max_interface_pae": 10.0, "min_plddt": 80.0}


def build_run(
    tmp_path,
    *,
    name: str,
    rounds: list[dict[str, Any]],
    arm: str = "agent",
    policy: str = "agent-heuristic",
    designs: list[Any] | None = None,
    decisions: list[dict[str, Any]] | None = None,
) -> RunStore:
    """Write a synthetic run directory with a hand-built decision log."""
    store = RunStore.create(tmp_path, name)
    store.write_manifest(
        {"run_id": name, "arm": arm, "policy": policy, "thresholds": THRESHOLDS, "seed": 0}
    )
    for record in rounds:
        with (store.root / "rounds.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    for decision in decisions or []:
        with (store.root / "decisions.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(decision) + "\n")
    for design in designs or []:
        store.append_design(design)
    return store


def round_record(
    index: int,
    *,
    n_designs: int = 32,
    n_passing: int = 0,
    best_ipae: float | None = 15.0,
    best_plddt: float | None = 70.0,
    reason: str = "",
    hotspots: tuple[str, ...] = ("A1", "A2"),
    best_by_backbone: dict[str, float] | None = None,
    gpu_seconds: float = 500.0,
    temperature: float = 0.1,
    seqs_per_backbone: int = 8,
    n_backbones: int = 4,
    reuse: tuple[str, ...] = (),
    length_range: tuple[int, int] = (55, 95),
) -> dict[str, Any]:
    return {
        "round_index": index,
        "plan": {
            "n_backbones": n_backbones,
            "seqs_per_backbone": seqs_per_backbone,
            "length_range": list(length_range),
            "temperature": temperature,
            "hotspots": list(hotspots),
            "reuse_backbones": list(reuse),
            "stated_reason": reason,
            "evidence": {},
        },
        "n_designs": n_designs,
        "n_passing": n_passing,
        "gpu_seconds": gpu_seconds,
        "best_interface_pae": best_ipae,
        "median_interface_pae": None if best_ipae is None else best_ipae + 4,
        "best_plddt": best_plddt,
        "median_plddt": None if best_plddt is None else best_plddt - 5,
        "per_filter_pass": {},
        "backbones": [],
        "passing_backbones": [],
        "best_by_backbone": best_by_backbone or {},
    }


# -- premature abandonment ---------------------------------------------------


def test_premature_abandonment_fires_on_a_backbone_within_reach_that_was_dropped(tmp_path):
    store = build_run(
        tmp_path,
        name="abandon",
        rounds=[
            round_record(0, best_ipae=11.2, best_by_backbone={"bb_good": 11.2}),
            round_record(1, best_ipae=18.0, best_by_backbone={"bb_other": 18.0}),
            round_record(2, best_ipae=19.0, best_by_backbone={"bb_other2": 19.0}),
        ],
    )
    report = classify_run(store)
    finding = report.example_of(FailureMode.PREMATURE_ABANDONMENT)
    assert finding is not None
    assert finding.evidence["backbone"] == "bb_good"
    assert finding.evidence["rounds_after"] == 2
    assert "pbd rerun-backbone" in finding.confirms_with


def test_premature_abandonment_ignores_backbones_that_were_never_close(tmp_path):
    store = build_run(
        tmp_path,
        name="far",
        rounds=[
            round_record(0, best_by_backbone={"bb_bad": 22.0}),
            round_record(1, best_by_backbone={"bb_other": 21.0}),
        ],
    )
    assert classify_run(store).counts()["premature_abandonment"] == 0


def test_premature_abandonment_ignores_a_backbone_that_did_produce_a_pass(tmp_path):
    from protein_binder.filters import get_threshold_set

    passing = design_with("d1", backbone_id="bb_good", interface_pae=8.0)
    passing.verdict = get_threshold_set("default").evaluate(passing.scores)
    assert passing.verdict.passed

    store = build_run(
        tmp_path,
        name="passed",
        rounds=[
            round_record(0, best_ipae=8.0, n_passing=1, best_by_backbone={"bb_good": 8.0}),
            round_record(1, best_by_backbone={"bb_other": 18.0}),
            round_record(2, best_by_backbone={"bb_other2": 19.0}),
        ],
        designs=[passing],
    )
    assert classify_run(store).counts()["premature_abandonment"] == 0


def test_premature_abandonment_does_not_fire_when_the_run_simply_ended(tmp_path):
    store = build_run(
        tmp_path,
        name="ended",
        rounds=[
            round_record(0, best_by_backbone={"bb_other": 18.0}),
            round_record(1, best_ipae=11.0, best_by_backbone={"bb_good": 11.0}),
        ],
    )
    assert classify_run(store).counts()["premature_abandonment"] == 0


# -- metric tunnel vision ----------------------------------------------------


def test_tunnel_vision_fires_when_plddt_climbs_and_the_interface_does_not(tmp_path):
    reason = "designs are failing only on pLDDT; lowering temperature"
    store = build_run(
        tmp_path,
        name="tunnel",
        rounds=[
            round_record(0, best_plddt=72.0, best_ipae=16.0),
            round_record(1, best_plddt=80.0, best_ipae=16.1, reason=reason),
            round_record(2, best_plddt=88.0, best_ipae=16.2, reason=reason),
        ],
    )
    finding = classify_run(store).example_of(FailureMode.METRIC_TUNNEL_VISION)
    assert finding is not None
    assert finding.evidence["plddt_start"] == 72.0
    assert finding.evidence["plddt_end"] == 88.0


def test_tunnel_vision_does_not_fire_when_the_interface_is_improving_too(tmp_path):
    reason = "chasing pLDDT"
    store = build_run(
        tmp_path,
        name="improving",
        rounds=[
            round_record(0, best_plddt=72.0, best_ipae=18.0),
            round_record(1, best_plddt=80.0, best_ipae=15.0, reason=reason),
            round_record(2, best_plddt=88.0, best_ipae=12.0, reason=reason),
        ],
    )
    assert classify_run(store).counts()["metric_tunnel_vision"] == 0


def test_tunnel_vision_does_not_fire_once_the_interface_clears_the_threshold(tmp_path):
    reason = "chasing pLDDT"
    store = build_run(
        tmp_path,
        name="cleared",
        rounds=[
            round_record(0, best_plddt=72.0, best_ipae=9.0),
            round_record(1, best_plddt=82.0, best_ipae=9.0, reason=reason),
            round_record(2, best_plddt=92.0, best_ipae=9.0, reason=reason),
        ],
    )
    assert classify_run(store).counts()["metric_tunnel_vision"] == 0


# -- diagnosis confusion -----------------------------------------------------


def test_diagnosis_confusion_fires_on_resampling_a_dead_epitope(tmp_path):
    reason = "raising the sampling count and lowering temperature"
    store = build_run(
        tmp_path,
        name="dead",
        rounds=[
            round_record(i, best_ipae=19.0 + i * 0.1, reason=reason, hotspots=("A1", "A2"))
            for i in range(4)
        ],
    )
    finding = classify_run(store).example_of(FailureMode.DIAGNOSIS_CONFUSION)
    assert finding is not None
    assert finding.evidence["hotspots"] == ["A1", "A2"]
    assert len(finding.evidence["rounds"]) == 4


def test_diagnosis_confusion_does_not_fire_when_the_epitope_was_changed(tmp_path):
    reason = "raising the sampling count"
    store = build_run(
        tmp_path,
        name="moved",
        rounds=[
            round_record(0, best_ipae=19.0, reason=reason, hotspots=("A1", "A2")),
            round_record(1, best_ipae=19.0, reason=reason, hotspots=("A1", "A2")),
            round_record(2, best_ipae=18.0, reason="moving the epitope", hotspots=("A3", "A4")),
            round_record(3, best_ipae=18.0, reason=reason, hotspots=("A3", "A4")),
        ],
    )
    assert classify_run(store).counts()["diagnosis_confusion"] == 0


def test_diagnosis_confusion_does_not_fire_when_something_was_close(tmp_path):
    reason = "raising the sampling count"
    store = build_run(
        tmp_path,
        name="close",
        rounds=[round_record(i, best_ipae=12.0, reason=reason) for i in range(4)],
    )
    assert classify_run(store).counts()["diagnosis_confusion"] == 0


# -- single sample overtrust -------------------------------------------------


def test_single_sample_overtrust_fires_when_an_expansion_rests_on_one_design(tmp_path):
    store = build_run(
        tmp_path,
        name="overtrust",
        rounds=[
            round_record(
                0,
                n_designs=8,
                best_ipae=11.0,
                best_by_backbone={"bb0": 11.0, "bb1": 18.0},
            ),
            round_record(1, n_designs=64, best_ipae=11.5),
        ],
        decisions=[
            {
                "round": 1,
                "tool": "adapt_parameters",
                "params": {},
                "evidence": {"best_ipae": 11.0},
                "stated_reason": "expanding on the one backbone under ipAE 12",
                "gpu_seconds": 0.0,
                "budget_remaining_s": 500.0,
            }
        ],
    )
    finding = classify_run(store).example_of(FailureMode.SINGLE_SAMPLE_OVERTRUST)
    assert finding is not None
    assert finding.evidence["designs_supporting_the_claim"] == 1


def test_single_sample_overtrust_does_not_fire_when_several_designs_agree(tmp_path):
    store = build_run(
        tmp_path,
        name="agreeing",
        rounds=[
            round_record(
                0,
                n_designs=8,
                best_ipae=11.0,
                best_by_backbone={"bb0": 11.0, "bb1": 10.5, "bb2": 9.0},
            ),
            round_record(1, n_designs=64, best_ipae=10.0),
        ],
        decisions=[
            {
                "round": 1,
                "tool": "adapt_parameters",
                "params": {},
                "evidence": {"best_ipae": 11.0},
                "stated_reason": "three backbones under ipAE 12",
                "gpu_seconds": 0.0,
                "budget_remaining_s": 500.0,
            }
        ],
    )
    assert classify_run(store).counts()["single_sample_overtrust"] == 0


# -- budget misread ----------------------------------------------------------


def test_budget_misread_fires_on_a_final_round_too_small_to_expect_a_pass(tmp_path):
    store = build_run(
        tmp_path,
        name="misread",
        rounds=[
            round_record(0, n_designs=100, n_passing=2),
            round_record(1, n_designs=4, n_passing=0, gpu_seconds=140.0),
        ],
    )
    finding = classify_run(store).example_of(FailureMode.BUDGET_MISREAD)
    assert finding is not None
    assert finding.evidence["expected_passes"] == pytest.approx(0.08)


def test_budget_misread_does_not_fire_when_the_final_round_was_large_enough(tmp_path):
    store = build_run(
        tmp_path,
        name="sized",
        rounds=[
            round_record(0, n_designs=100, n_passing=5),
            round_record(1, n_designs=40, n_passing=1),
        ],
    )
    assert classify_run(store).counts()["budget_misread"] == 0


def test_budget_misread_needs_an_observed_pass_rate_to_judge_against(tmp_path):
    store = build_run(
        tmp_path,
        name="norate",
        rounds=[
            round_record(0, n_designs=100, n_passing=0),
            round_record(1, n_designs=2, n_passing=0),
        ],
    )
    assert classify_run(store).counts()["budget_misread"] == 0


# -- parameter thrash --------------------------------------------------------


def test_parameter_thrash_fires_when_several_knobs_move_at_once(tmp_path):
    store = build_run(
        tmp_path,
        name="thrash",
        rounds=[
            round_record(0, temperature=0.1, seqs_per_backbone=8, length_range=(55, 95)),
            round_record(1, temperature=0.3, seqs_per_backbone=32, length_range=(60, 70)),
        ],
    )
    finding = classify_run(store).example_of(FailureMode.PARAMETER_THRASH)
    assert finding is not None
    assert set(finding.evidence["changed"]) >= {"temperature", "seqs_per_backbone"}


def test_parameter_thrash_does_not_fire_on_a_single_change(tmp_path):
    store = build_run(
        tmp_path,
        name="careful",
        rounds=[
            round_record(0, temperature=0.1),
            round_record(1, temperature=0.05),
            round_record(2, temperature=0.02),
        ],
    )
    assert classify_run(store).counts()["parameter_thrash"] == 0


def test_switching_to_reuse_counts_as_one_decision_not_two(tmp_path):
    """n_backbones and reuse_backbones necessarily move together."""
    store = build_run(
        tmp_path,
        name="reuse",
        rounds=[
            round_record(0, n_backbones=4, reuse=()),
            round_record(1, n_backbones=0, reuse=("bb0",)),
        ],
    )
    assert classify_run(store).counts()["parameter_thrash"] == 0


# -- gating ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arm", "policy", "expected"),
    [
        ("agent", "agent-heuristic", True),
        ("agent", "agent-claude", True),
        ("mcp", "mcp-client", True),
        ("fixed", "fixed", False),
        ("random", "random", False),
    ],
)
def test_only_score_reading_arms_are_classified(arm, policy, expected):
    assert reads_scores(arm=arm, policy=policy) is expected


def test_the_random_arm_is_not_charged_with_misreading_evidence(tmp_path):
    """It never reads any; thrash and abandonment are its definition, not a failure."""
    rounds = [
        round_record(0, temperature=0.3, seqs_per_backbone=32, best_by_backbone={"bb0": 11.0}),
        round_record(1, temperature=0.05, seqs_per_backbone=4, length_range=(60, 70)),
        round_record(2, temperature=0.2, seqs_per_backbone=16, length_range=(55, 95)),
    ]
    store = build_run(tmp_path, name="random-run", rounds=rounds, arm="random", policy="random")
    report = classify_run(store)
    assert report.score_reading is False
    assert report.counts()["parameter_thrash"] == 0
    assert report.counts()["premature_abandonment"] == 0
    assert "parameter_thrash" in report.skipped_modes

    same_log_as_agent = build_run(tmp_path, name="agent-run", rounds=rounds)
    assert classify_run(same_log_as_agent).counts()["parameter_thrash"] > 0


def test_detector_settings_change_the_counts_and_are_reported(tmp_path):
    store = build_run(
        tmp_path,
        name="margin",
        rounds=[
            round_record(0, best_ipae=13.0, best_by_backbone={"bb0": 13.0}),
            round_record(1, best_ipae=18.0, best_by_backbone={"bb1": 18.0}),
        ],
    )
    strict = classify_run(store, settings=DetectorSettings(reachable_margin=1.0))
    loose = classify_run(store, settings=DetectorSettings(reachable_margin=5.0))
    assert strict.counts()["premature_abandonment"] == 0
    assert loose.counts()["premature_abandonment"] == 1


def test_markdown_lists_every_mode_and_the_settings_behind_it(tmp_path):
    store = build_run(
        tmp_path,
        name="md",
        rounds=[
            round_record(0, best_ipae=11.2, best_by_backbone={"bb_good": 11.2}),
            round_record(1, best_ipae=18.0, best_by_backbone={"bb_other": 18.0}),
            round_record(2, best_ipae=19.0, best_by_backbone={"bb3": 19.0}),
        ],
    )
    markdown = format_taxonomy_markdown([classify_run(store)])
    for mode in FailureMode:
        assert f"`{mode.value}`" in markdown
    assert "No instance found in these runs." in markdown
    assert "Detector settings" in markdown
    assert "reachable_margin" in markdown
