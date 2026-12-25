"""The run store.

Runs are append-only so an interrupted run still reads back, and the taxonomy
can be re-derived from the files alone months later.
"""

from __future__ import annotations

import json

import pytest

from helpers import design_with
from protein_binder.runstore import RunStore, iter_runs, new_run_id
from protein_binder.types import Decision, RoundPlan, RoundSummary


def _summary(round_index: int = 0) -> RoundSummary:
    plan = RoundPlan(
        n_backbones=2,
        seqs_per_backbone=4,
        length_range=(55, 75),
        temperature=0.1,
        hotspots=("A1", "A2"),
        stated_reason="because",
        evidence={"best_ipae": 11.4},
    )
    return RoundSummary(
        round_index=round_index,
        plan=plan,
        n_designs=8,
        n_passing=1,
        gpu_seconds=123.0,
        best_interface_pae=9.1,
        median_interface_pae=14.2,
        best_plddt=88.0,
        median_plddt=71.0,
        per_filter_pass={"interface_pae": 3},
        backbones=("bb0", "bb1"),
        passing_backbones=("bb0",),
        best_by_backbone={"bb0": 9.1, "bb1": 15.0},
    )


def test_designs_round_trip_through_jsonl(tmp_path):
    store = RunStore.create(tmp_path, "run-1")
    original = design_with("d1", interface_pae=7.5)
    store.append_design(original)
    (reloaded,) = store.read_designs()
    assert reloaded.design_id == "d1"
    assert reloaded.scores is not None
    assert reloaded.scores.interface_pae == 7.5
    assert reloaded.length == original.length


def test_decisions_round_trip_and_keep_the_spec_schema(tmp_path):
    store = RunStore.create(tmp_path, "run-2")
    store.append_decision(
        Decision(
            round=3,
            tool="design_sequences",
            params={"backbone": "bb_017", "n": 48, "temperature": 0.2},
            evidence={"prev_round_pass_rate": 0.02, "best_ipae": 11.4},
            stated_reason="raising sampling count on the only family under ipAE 12",
            gpu_seconds=410.0,
            budget_remaining_s=7200.0,
        )
    )
    raw = json.loads((store.root / "decisions.jsonl").read_text(encoding="utf-8").strip())
    assert set(raw) == {
        "round",
        "tool",
        "params",
        "evidence",
        "stated_reason",
        "gpu_seconds",
        "budget_remaining_s",
    }
    (decision,) = store.read_decisions()
    assert decision.params["backbone"] == "bb_017"


def test_rounds_and_manifest_round_trip(tmp_path):
    store = RunStore.create(tmp_path, "run-3")
    store.append_round(_summary(0))
    store.append_round(_summary(1))
    store.write_manifest({"run_id": "run-3", "arm": "agent"})
    assert [r["round_index"] for r in store.read_rounds()] == [0, 1]
    assert store.read_manifest()["arm"] == "agent"
    assert store.read_rounds()[0]["plan"]["stated_reason"] == "because"


def test_creating_an_existing_run_is_refused(tmp_path):
    RunStore.create(tmp_path, "run-4")
    with pytest.raises(FileExistsError):
        RunStore.create(tmp_path, "run-4")
    with pytest.raises(FileNotFoundError):
        RunStore.open(tmp_path, "never-made")


def test_reads_are_empty_rather_than_failing_on_a_run_with_no_output(tmp_path):
    store = RunStore.create(tmp_path, "run-5")
    assert store.read_designs() == []
    assert store.read_decisions() == []
    assert store.read_rounds() == []
    assert store.read_report() == {}
    assert store.read_manifest() == {}


def test_iter_runs_only_yields_directories_with_a_manifest(tmp_path):
    with_manifest = RunStore.create(tmp_path, "run-a")
    with_manifest.write_manifest({"run_id": "run-a"})
    RunStore.create(tmp_path, "run-b")  # no manifest: still in flight
    (tmp_path / "not-a-run.txt").write_text("x", encoding="utf-8")
    assert [s.run_id for s in iter_runs(tmp_path)] == ["run-a"]
    assert list(iter_runs(tmp_path / "missing")) == []


def test_a_corrupt_jsonl_line_names_the_file_and_line(tmp_path):
    store = RunStore.create(tmp_path, "run-6")
    (store.root / "rounds.jsonl").write_text('{"round_index": 0}\n\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"rounds\.jsonl:3 is not valid JSON"):
        store.read_rounds()


def test_fasta_records_provenance_for_every_design(tmp_path):
    store = RunStore.create(tmp_path, "run-7")
    store.write_sequences_fasta([design_with("d1"), design_with("d2")])
    text = (store.sequence_dir / "designs.fasta").read_text(encoding="utf-8")
    assert text.count(">") == 2
    assert "backbone=bb0" in text


def test_run_ids_name_their_arm_and_seed():
    run_id = new_run_id("agent", 3)
    assert "-agent-s3-" in run_id
