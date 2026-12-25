"""Pre-flight arithmetic.

These tests pin the warnings, not the formatting. Each warning exists to stop a
specific way of wasting a GPU rental, so each gets a case that fires it and the
budget-sizing tests check it stays quiet when the config is actually sound.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from helpers import make_config
from protein_binder.config import load_config
from protein_binder.preflight import format_preflight, preflight, round_cost

REPO = Path(__file__).parents[1]


def test_round_cost_sums_the_stages(tmp_path, synthetic_target):
    config = make_config(tmp_path, synthetic_target)
    cost = round_cost(config)
    assert cost.sequences == cost.backbones * config.round_defaults.seqs_per_backbone
    assert cost.predictions == cost.sequences
    assert cost.total_seconds == pytest.approx(
        cost.diffuse_seconds + cost.design_seconds + cost.predict_seconds + cost.affinity_seconds
    )


def test_affinity_costs_nothing_when_it_is_not_scored(tmp_path, synthetic_target):
    config = make_config(tmp_path, synthetic_target)
    assert not config.round_defaults.score_affinity
    assert round_cost(config).affinity_seconds == 0.0


def test_a_budget_too_small_to_adapt_over_is_flagged(tmp_path, synthetic_target):
    """Two rounds is one decision; calling that arm adaptive overstates it."""
    config = make_config(tmp_path, synthetic_target)
    cost = round_cost(config)
    tight = _with_budget(config, cost.total_seconds * 2)
    report = preflight(tight)
    assert any("to adapt over" in w for w in report.warnings)


def test_a_sound_budget_warns_only_about_calibration(tmp_path, synthetic_target):
    """A config with rounds big enough to score and budget enough to adapt."""
    config = _well_sized(make_config(tmp_path, synthetic_target))
    report = preflight(config)
    assert all("calibrated" in w for w in report.warnings), report.warnings


def test_a_budget_the_round_cap_cuts_short_is_flagged(tmp_path, synthetic_target):
    """If arms stop on max_rounds the budget is not the matched constraint."""
    config = make_config(tmp_path, synthetic_target)
    cost = round_cost(config)
    generous = _with_budget(config, cost.total_seconds * (config.agent.max_rounds + 5))
    report = preflight(generous)
    assert any("max_rounds" in w for w in report.warnings)


def test_an_underpowered_budget_is_flagged_as_a_plumbing_test(tmp_path, synthetic_target):
    config = _with_budget(make_config(tmp_path, synthetic_target), 2_000.0)
    report = preflight(config)
    assert any("plumbing test" in w for w in report.warnings)


def test_the_power_warning_clears_once_the_budget_is_large_enough(tmp_path, synthetic_target):
    report = preflight(_well_sized(make_config(tmp_path, synthetic_target)))
    assert not any("plumbing test" in w for w in report.warnings)


def test_calibrated_and_measured_are_different_claims(tmp_path, synthetic_target):
    """The bug this separation fixed printed 'measured - not measured'."""
    config = make_config(tmp_path, synthetic_target)
    assert not config.cost_model.calibrated
    report = preflight(_well_sized(config))
    assert report.cost_model_calibrated is False
    assert "ESTIMATED" in format_preflight(report)
    assert "calibrated — " not in format_preflight(report)


def _with_budget(config, budget_seconds: float):
    import dataclasses

    return dataclasses.replace(config, budget_seconds=budget_seconds)


def _well_sized(config):
    """Rounds large enough to expect passes, budget large enough to adapt."""
    import dataclasses

    defaults = dataclasses.replace(config.round_defaults, n_backbones=8, seqs_per_backbone=8)
    config = dataclasses.replace(config, round_defaults=defaults)
    agent = dataclasses.replace(config.agent, max_rounds=40)
    config = dataclasses.replace(config, agent=agent)
    return _with_budget(config, round_cost(config).total_seconds * 12)


# --- the committed real-target configs ---------------------------------------


@pytest.mark.parametrize("name", ["nipah_g.yaml", "nipah_g_cropped.yaml", "simulated.yaml"])
def test_the_committed_configs_load(name):
    assert load_config(REPO / "configs" / name).target.hotspots


def test_the_cropped_config_is_the_one_that_is_powered():
    """The whole reason the cropped target exists.

    If this ever flips, the recommendation in configs/nipah_g.yaml and
    docs/target.md is wrong and one of them has to change.
    """
    full = preflight(load_config(REPO / "configs" / "nipah_g.yaml"))
    cropped = preflight(load_config(REPO / "configs" / "nipah_g_cropped.yaml"))
    assert any("plumbing test" in w for w in full.warnings)
    assert not any("plumbing test" in w for w in cropped.warnings)
    assert cropped.designs_in_budget > 3 * full.designs_in_budget


def test_both_real_configs_share_the_derived_hotspots():
    """The crop must not quietly move the epitope."""
    full = load_config(REPO / "configs" / "nipah_g.yaml")
    cropped = load_config(REPO / "configs" / "nipah_g_cropped.yaml")
    assert full.target.hotspots == cropped.target.hotspots
    recorded = yaml.safe_load((REPO / "data" / "nipah_g_hotspots.json").read_text())
    assert tuple(recorded["residues"]) == full.target.hotspots


def test_the_committed_hotspots_record_their_provenance():
    recorded = yaml.safe_load((REPO / "data" / "nipah_g_hotspots.json").read_text())
    assert recorded["reference_sha256"]
    assert recorded["target_chain"] == "A"
    assert recorded["binder_chain"] == "B"
    assert recorded["n_contacts_found"] == 35
    assert "most buried" in recorded["selected"]
