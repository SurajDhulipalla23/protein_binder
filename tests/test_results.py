"""The results table.

The table's job is to make a weak result look weak. These tests are mostly
about the guard rails: spread reported alongside every mean, overlap flagged,
and a refusal to quietly pool runs that are not comparable.
"""

from __future__ import annotations

import pytest

from protein_binder.analysis.results import (
    Spread,
    build_results,
    format_results_markdown,
    per_run_markdown,
)
from protein_binder.arms import run_arm
from protein_binder.runstore import RunStore


def _write_run(
    tmp_path,
    *,
    name: str,
    arm: str,
    seed: int,
    passing: int,
    gpu_seconds: float = 3600.0,
    clusters: int = 3,
    accounting_mode: str = "simulated",
    backend_kind: str = "simulated",
    folding_model: str = "boltz2",
    thresholds_verified: bool = False,
) -> RunStore:
    store = RunStore.create(tmp_path, name)
    store.write_manifest(
        {"run_id": name, "arm": arm, "seed": seed, "accounting_mode": accounting_mode}
    )
    store.write_report(
        {
            "arm": arm,
            "seed": seed,
            "policy": arm,
            "n_designs": 100,
            "n_rounds": 4,
            "thresholds_verified": thresholds_verified,
            "backend": {"kind": backend_kind, "folding_model": folding_model},
            "filters": {"n_passed": passing},
            "metrics": {
                "n_passing": passing,
                "gpu_seconds": gpu_seconds,
                "passing_per_gpu_hour": passing / (gpu_seconds / 3600.0),
                "diversity_clusters": clusters,
                "largest_cluster_share": 0.5,
                "wasted_budget_fraction": 0.2,
            },
        }
    )
    return store


def test_spread_reports_mean_and_range():
    spread = Spread.of([1.0, 3.0, 5.0])
    assert spread.mean == 3.0
    assert (spread.low, spread.high) == (1.0, 5.0)
    assert spread.n == 3
    assert spread.sd > 0
    single = Spread.of([2.0])
    assert single.sd == 0.0
    assert Spread.of([]).n == 0


def test_overlapping_ranges_are_detected():
    assert Spread.of([1.0, 5.0]).overlaps(Spread.of([4.0, 9.0]))
    assert not Spread.of([1.0, 2.0]).overlaps(Spread.of([5.0, 6.0]))
    # With no data, nothing has been separated.
    assert Spread.of([]).overlaps(Spread.of([1.0]))


def test_the_baseline_is_normalised_to_one_and_others_relative_to_it(tmp_path):
    for seed in range(3):
        _write_run(tmp_path, name=f"f{seed}", arm="fixed", seed=seed, passing=10)
        _write_run(tmp_path, name=f"a{seed}", arm="agent", seed=seed, passing=30)
    table = build_results(tmp_path)
    assert table.normalised("fixed") == pytest.approx(1.0)
    assert table.normalised("agent") == pytest.approx(3.0)
    markdown = format_results_markdown(table)
    assert "1.00x" in markdown
    assert "3.00x" in markdown


def test_an_overlapping_arm_is_flagged_in_the_table(tmp_path):
    """A win on the mean that overlaps the baseline's range is not a win."""
    for seed, (fixed, agent) in enumerate([(10, 11), (20, 21), (30, 9)]):
        _write_run(tmp_path, name=f"f{seed}", arm="fixed", seed=seed, passing=fixed)
        _write_run(tmp_path, name=f"a{seed}", arm="agent", seed=seed, passing=agent)
    markdown = format_results_markdown(build_results(tmp_path))
    assert "⚠︎" in markdown
    assert "not separated from seed noise" in markdown


def test_mixing_accounting_modes_warns(tmp_path):
    _write_run(tmp_path, name="sim", arm="fixed", seed=0, passing=5)
    _write_run(
        tmp_path,
        name="real",
        arm="agent",
        seed=0,
        passing=5,
        accounting_mode="measured",
        backend_kind="subprocess",
    )
    warnings = " ".join(build_results(tmp_path).warnings)
    assert "accounting modes" in warnings
    assert "must not be pooled" in warnings


def test_mixing_refolding_models_warns(tmp_path):
    _write_run(tmp_path, name="b", arm="fixed", seed=0, passing=5, folding_model="boltz2")
    _write_run(tmp_path, name="e", arm="fixed", seed=1, passing=5, folding_model="esmfold")
    warnings = " ".join(build_results(tmp_path).warnings)
    assert "refolding models" in warnings
    assert "cross-check" in warnings


def test_simulated_runs_and_unverified_thresholds_warn(tmp_path):
    _write_run(tmp_path, name="sim", arm="fixed", seed=0, passing=5)
    warnings = " ".join(build_results(tmp_path).warnings)
    assert "simulated backend" in warnings
    assert "not marked verified" in warnings


def test_fewer_than_three_seeds_warns(tmp_path):
    _write_run(tmp_path, name="one", arm="fixed", seed=0, passing=5)
    assert any("fewer than three seeds" in w for w in build_results(tmp_path).warnings)


def test_three_seeds_per_arm_does_not_warn_about_seeds(tmp_path):
    for seed in range(3):
        _write_run(tmp_path, name=f"f{seed}", arm="fixed", seed=seed, passing=5)
    assert not any("fewer than three seeds" in w for w in build_results(tmp_path).warnings)


def test_unfinished_runs_are_ignored(tmp_path):
    _write_run(tmp_path, name="done", arm="fixed", seed=0, passing=5)
    store = RunStore.create(tmp_path, "in-flight")
    store.write_manifest({"run_id": "in-flight", "arm": "agent", "seed": 0})
    table = build_results(tmp_path)
    assert [a.arm for a in table.arms] == ["fixed"]


def test_no_runs_gives_a_table_that_says_so(tmp_path):
    table = build_results(tmp_path)
    assert table.arms == ()
    assert "no finished runs found" in table.warnings
    assert "No finished runs found" in format_results_markdown(table)


def test_the_table_lists_every_run_individually(tmp_path):
    for seed in range(2):
        _write_run(tmp_path, name=f"f{seed}", arm="fixed", seed=seed, passing=5)
    listing = per_run_markdown(build_results(tmp_path))
    assert listing.count("| fixed |") == 2


def test_real_runs_flow_through_the_table(config, tmp_path):
    """End to end: run the arms, then build the table from what they wrote."""
    runs = tmp_path / "runs"
    for arm in ("fixed", "agent", "random"):
        run_arm(config, arm=arm, seed=0, base_dir=runs)
    table = build_results(runs)
    assert {a.arm for a in table.arms} == {"fixed", "agent", "random"}
    assert table.arms[0].arm == "fixed", "the baseline should be listed first"
    assert all(a.passing_per_gpu_hour.n == 1 for a in table.arms)
    assert "Passing / GPU-hour" in format_results_markdown(table)
