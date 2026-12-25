"""The GPU-second ledger.

The budget is the experiment's only control variable, so these tests are about
one property: an arm cannot spend more than it was given, and cannot be charged
in a unit the run does not use.
"""

from __future__ import annotations

import pytest

from protein_binder.budget import (
    BudgetExhausted,
    BudgetLedger,
    CostModel,
    wasted_fraction,
)
from protein_binder.types import Stage


def test_charging_tracks_stage_and_round():
    ledger = BudgetLedger(total_seconds=1000.0)
    ledger.charge(Stage.DIFFUSE, 100.0, round_index=0)
    ledger.charge(Stage.PREDICT, 250.0, round_index=0)
    ledger.charge(Stage.PREDICT, 50.0, round_index=1)
    assert ledger.spent == 400.0
    assert ledger.remaining == 600.0
    assert ledger.spent_by_stage == {"diffuse": 100.0, "predict": 300.0}
    assert ledger.spent_by_round == {0: 350.0, 1: 50.0}


def test_a_charge_that_would_exceed_the_budget_is_refused_and_records_nothing():
    ledger = BudgetLedger(total_seconds=100.0)
    ledger.charge(Stage.DIFFUSE, 90.0)
    with pytest.raises(BudgetExhausted, match="would exceed the budget"):
        ledger.charge(Stage.PREDICT, 20.0)
    assert ledger.spent == 90.0
    assert "predict" not in ledger.spent_by_stage


def test_a_charge_that_exactly_exhausts_the_budget_is_allowed():
    ledger = BudgetLedger(total_seconds=100.0)
    ledger.charge(Stage.DIFFUSE, 100.0)
    assert ledger.remaining == 0.0
    assert ledger.exhausted


def test_cost_model_charging_is_refused_in_measured_mode_and_vice_versa():
    """Mixing simulated and measured seconds would make the metric meaningless."""
    simulated = BudgetLedger(total_seconds=100.0, mode="simulated")
    measured = BudgetLedger(total_seconds=100.0, mode="measured")
    with (
        pytest.raises(RuntimeError, match="only valid in 'measured' mode"),
        simulated.measure(Stage.PREDICT),
    ):
        pass
    with pytest.raises(RuntimeError, match="only valid in 'simulated' mode"):
        measured.charge_estimate(Stage.PREDICT, 1, CostModel())


def test_measure_charges_wall_clock_even_when_the_block_raises():
    ledger = BudgetLedger(total_seconds=100.0, mode="measured")
    with pytest.raises(ValueError), ledger.measure(Stage.PREDICT):
        raise ValueError("tool failed")
    # A failed GPU call still consumed GPU time; not charging it would let a
    # crashy arm buy extra budget.
    assert ledger.spent > 0


def test_invalid_ledgers_are_rejected():
    with pytest.raises(ValueError, match="must be positive"):
        BudgetLedger(total_seconds=0.0)
    with pytest.raises(ValueError, match="simulated"):
        BudgetLedger(total_seconds=10.0, mode="wallclock")
    with pytest.raises(ValueError, match="negative"):
        BudgetLedger(total_seconds=10.0).charge(Stage.DIFFUSE, -1.0)


def test_cost_model_estimates_scale_with_units():
    model = CostModel(seconds_per_fold=30.0)
    assert model.estimate(Stage.PREDICT, 0) == 0.0
    assert model.estimate(Stage.PREDICT, 4) == 120.0


def test_wasted_fraction_counts_only_rounds_with_no_pass():
    spent = {0: 100.0, 1: 300.0, 2: 100.0}
    passing = {0: 2, 1: 0, 2: 0}
    assert wasted_fraction(spent, passing) == pytest.approx(0.8)
    assert wasted_fraction({}, {}) == 0.0
    assert wasted_fraction({0: 10.0}, {0: 1}) == 0.0
