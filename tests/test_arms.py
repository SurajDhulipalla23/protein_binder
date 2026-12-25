"""The three arms, end to end on the simulated backend.

The properties that matter are not the scores — those are invented — but the
ones the comparison rests on: no arm overspends, every arm is reproducible from
its seed, and every decision reaches the log.
"""

from __future__ import annotations

import pytest

from helpers import make_config
from protein_binder.arms import run_arm
from protein_binder.arms.policies import (
    FixedPolicy,
    HeuristicAgentPolicy,
    PolicyState,
    RandomReallocationPolicy,
    build_policy,
    hotspot_candidates,
)
from protein_binder.runstore import RunStore

ARMS = ("fixed", "agent", "random")


@pytest.mark.parametrize("arm", ARMS)
def test_an_arm_runs_to_the_budget_without_exceeding_it(arm, config, tmp_path):
    result = run_arm(config, arm=arm, seed=0, base_dir=tmp_path / "runs")
    spent = result.report["budget"]["spent_seconds"]
    assert 0 < spent <= config.budget_seconds
    assert result.report["budget"]["remaining_seconds"] >= 0
    assert result.report["n_rounds"] >= 1
    assert result.report["metrics"]["gpu_seconds"] == pytest.approx(spent)


@pytest.mark.parametrize("arm", ARMS)
def test_an_arm_is_reproducible_from_its_seed(arm, tmp_path, synthetic_target):
    config = make_config(tmp_path, synthetic_target)
    first = run_arm(config, arm=arm, seed=5, base_dir=tmp_path / "a")
    second = run_arm(config, arm=arm, seed=5, base_dir=tmp_path / "b")
    assert first.report["metrics"] == second.report["metrics"]
    assert [d.sequence for d in first.designs] == [d.sequence for d in second.designs]


def test_different_seeds_give_different_runs(tmp_path, synthetic_target):
    config = make_config(tmp_path, synthetic_target)
    a = run_arm(config, arm="fixed", seed=1, base_dir=tmp_path / "a")
    b = run_arm(config, arm="fixed", seed=2, base_dir=tmp_path / "b")
    assert [d.sequence for d in a.designs] != [d.sequence for d in b.designs]


@pytest.mark.parametrize("arm", ARMS)
def test_every_round_writes_a_decision_with_a_stated_reason(arm, config, tmp_path):
    result = run_arm(config, arm=arm, seed=0, base_dir=tmp_path / "runs")
    decisions = result.store.read_decisions()
    assert decisions
    adapts = [d for d in decisions if d.tool == "adapt_parameters"]
    assert len(adapts) == result.report["n_rounds"]
    assert all(d.stated_reason for d in adapts)
    # Budget accounting in the log must agree with the ledger.
    assert sum(d.gpu_seconds for d in decisions) == pytest.approx(
        result.report["budget"]["spent_seconds"], abs=0.01
    )
    assert all(d.budget_remaining_s >= 0 for d in decisions)


def test_the_fixed_arm_never_changes_its_parameters(config, tmp_path):
    result = run_arm(config, arm="fixed", seed=0, base_dir=tmp_path / "runs")
    rounds = result.store.read_rounds()
    assert len(rounds) > 1
    parameters = {
        (
            r["plan"]["n_backbones"],
            r["plan"]["seqs_per_backbone"],
            r["plan"]["temperature"],
            tuple(r["plan"]["hotspots"]),
        )
        for r in rounds
    }
    assert len(parameters) == 1


def test_the_agent_arm_adapts_and_concentrates(config, tmp_path):
    """The hypothesis in SPEC.md: the agent reuses what scores well.

    This asserts the mechanism, not the win. Whether concentrating helps is the
    experiment's question; that it concentrates at all is a property of the
    policy and should be pinned down.
    """
    result = run_arm(config, arm="agent", seed=0, base_dir=tmp_path / "runs")
    rounds = result.store.read_rounds()
    assert any(r["plan"]["reuse_backbones"] for r in rounds[1:]), (
        "the agent never reused a backbone; the exploit rule did not fire"
    )


def test_a_run_report_is_readable_from_disk_alone(config, tmp_path):
    result = run_arm(config, arm="agent", seed=0, base_dir=tmp_path / "runs")
    reopened = RunStore.open(tmp_path / "runs", result.run_id)
    report = reopened.read_report()
    assert report["arm"] == "agent"
    assert report["metrics"]["n_passing"] == result.n_passing
    manifest = reopened.read_manifest()
    assert manifest["accounting_mode"] == "simulated"
    assert "simulat" in manifest["backend"]["warning"].lower()


def test_the_simulated_backend_marks_itself_as_not_a_result(config, tmp_path):
    result = run_arm(config, arm="fixed", seed=0, base_dir=tmp_path / "runs")
    assert result.report["backend"]["kind"] == "simulated"
    assert "not predictions" in result.report["backend"]["warning"]


def test_a_budget_too_small_for_one_round_stops_without_spending(tmp_path, synthetic_target):
    config = make_config(tmp_path, synthetic_target, budget_seconds=1.0)
    result = run_arm(config, arm="fixed", seed=0, base_dir=tmp_path / "runs")
    assert result.report["n_rounds"] == 0
    assert result.report["budget"]["spent_seconds"] == 0
    stops = [d for d in result.store.read_decisions() if d.tool == "get_run_summary"]
    assert stops and "cannot fund a round" in stops[0].stated_reason


def test_unknown_arm_names_are_refused(config):
    with pytest.raises(ValueError, match="unknown arm"):
        build_policy("agentic", config, seed=0)


def test_policies_stop_at_max_rounds(config):
    state = PolicyState(
        round_index=config.agent.max_rounds,
        rounds=[],
        budget_total_s=1000.0,
        budget_remaining_s=1000.0,
        config=config,
        thresholds=config.thresholds(),
    )
    for policy in (
        FixedPolicy(config=config),
        RandomReallocationPolicy(config=config, seed=0),
        HeuristicAgentPolicy(config=config, seed=0),
    ):
        assert policy.next_plan(state) is None


def test_the_random_arm_draws_only_from_the_shared_parameter_grid(config):
    """It is the control, so it must not have a wider menu than the agent."""
    from protein_binder.arms.policies import PARAMETER_GRID

    policy = RandomReallocationPolicy(config=config, seed=0)
    allowed_hotspots = set(hotspot_candidates(config.target.hotspots))
    for round_index in range(config.agent.max_rounds):
        state = PolicyState(
            round_index=round_index,
            rounds=[],
            budget_total_s=1000.0,
            budget_remaining_s=1000.0,
            config=config,
            thresholds=config.thresholds(),
        )
        plan = policy.next_plan(state)
        assert plan is not None
        assert plan.n_backbones in PARAMETER_GRID["n_backbones"]
        assert plan.seqs_per_backbone in PARAMETER_GRID["seqs_per_backbone"]
        assert plan.temperature in PARAMETER_GRID["temperature"]
        assert plan.hotspots in allowed_hotspots


def test_hotspot_candidates_stay_inside_the_declared_surface(config):
    declared = set(config.target.hotspots)
    candidates = hotspot_candidates(config.target.hotspots)
    assert candidates[0] == tuple(config.target.hotspots)
    assert all(set(c) <= declared for c in candidates)
    assert all(len(c) >= 2 for c in candidates)
    # A surface too small to subdivide yields itself only.
    assert hotspot_candidates(("A1", "A2")) == [("A1", "A2")]
