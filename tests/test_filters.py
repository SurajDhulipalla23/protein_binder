"""The filter code against the committed fixture set.

This is the test CI exists for: the filters are the only thing that turns a
pipeline's numbers into a claim, so every threshold comparison is checked on
both sides of its boundary and exactly on it.
"""

from __future__ import annotations

import pytest

from helpers import design_with
from protein_binder.filters import (
    INTERFACE_PAE,
    PLDDT,
    PUBLISHED_SETS,
    SELF_CONSISTENCY,
    apply_filters,
    get_threshold_set,
    summarise_scores,
)
from protein_binder.types import ComplexScores


def _scores(raw: dict[str, float]) -> ComplexScores:
    return ComplexScores(**raw, model="fixture")


def test_fixture_thresholds_match_the_code(filter_cases):
    """The fixture states the thresholds it expects; drift should fail loudly."""
    for name, expected in filter_cases["threshold_sets"].items():
        thresholds = get_threshold_set(name)
        actual = {
            key: value
            for key, value in thresholds.to_dict().items()
            if key.startswith(("max_", "min_")) and value is not None
        }
        assert actual == expected, f"threshold set {name} drifted from the fixture"


@pytest.mark.parametrize("set_name", sorted(PUBLISHED_SETS))
def test_fixture_cases(filter_cases, set_name):
    thresholds = get_threshold_set(set_name)
    for case in filter_cases["cases"]:
        verdict = thresholds.evaluate(_scores(case["scores"]))
        assert verdict.passed is case["expected"][set_name], (
            f"{set_name}: {case['name']} expected "
            f"{case['expected'][set_name]}, got {verdict.passed}"
        )


def test_fixture_failed_filter_lists(filter_cases):
    thresholds = get_threshold_set("default")
    for case in filter_cases["cases"]:
        expected = case.get("expected_failed_filters", {}).get("default")
        if expected is None:
            continue
        verdict = thresholds.evaluate(_scores(case["scores"]))
        assert sorted(verdict.failed_filters) == sorted(expected), case["name"]


def test_every_published_threshold_is_unverified_until_checked():
    """SPEC.md requires confirming each number against the primary text first.

    If this test starts failing, someone has marked a set verified — which is
    the right thing to do once it has actually been checked, and the moment to
    update docs/thresholds.md with the citation.
    """
    unverified = [name for name, t in PUBLISHED_SETS.items() if not t.verified]
    assert sorted(unverified) == sorted(PUBLISHED_SETS), (
        "a threshold set is marked verified; record the primary-text citation in "
        "docs/thresholds.md and update this test"
    )


def test_unscored_designs_are_excluded_from_the_pass_rate():
    """An unscored design has not been given the chance to fail."""
    designs = [
        design_with("passed"),
        design_with("failed", interface_pae=20.0),
        design_with("unscored", scored=False),
    ]
    report = apply_filters(designs, get_threshold_set("default"))
    assert report.n_scored == 2
    assert report.n_unscored == 1
    assert report.n_passed == 1
    assert report.pass_rate == 0.5


def test_sole_failure_counts_name_the_single_blocking_filter():
    designs = [
        design_with("ipae-only", interface_pae=14.0),
        design_with("plddt-only", plddt=70.0),
        design_with("two-failures", interface_pae=14.0, plddt=70.0),
    ]
    report = apply_filters(designs, get_threshold_set("default"))
    assert report.sole_failure_counts[INTERFACE_PAE] == 1
    assert report.sole_failure_counts[PLDDT] == 1
    assert report.sole_failure_counts[SELF_CONSISTENCY] == 0


def test_apply_filters_annotates_in_place_unless_told_not_to():
    designs = [design_with("d")]
    apply_filters(designs, get_threshold_set("default"), annotate=False)
    assert designs[0].verdict is None
    apply_filters(designs, get_threshold_set("default"))
    assert designs[0].verdict is not None
    assert designs[0].verdict.passed


def test_overriding_a_threshold_renames_the_set_and_clears_verification():
    overridden = get_threshold_set("default", {"max_interface_pae": 15.0})
    assert overridden.name == "default+override"
    assert overridden.verified is False
    assert overridden.max_interface_pae == 15.0
    assert "not the published set" in overridden.notes


def test_unknown_threshold_set_and_bad_override_are_rejected():
    with pytest.raises(KeyError, match="unknown threshold set"):
        get_threshold_set("nope")
    with pytest.raises(ValueError, match="cannot override"):
        get_threshold_set("default", {"max_plddt": 1.0})


def test_a_set_with_no_active_filters_never_passes():
    """A design cannot 'pass' a set that checks nothing."""
    from protein_binder.filters import ThresholdSet

    empty = ThresholdSet(name="empty")
    assert empty.active_filters() == ()
    assert (
        empty.evaluate(
            _scores(
                {"plddt": 99.0, "ptm": 0.9, "iptm": 0.9, "interface_pae": 1.0, "binder_rmsd": 0.1}
            )
        ).passed
        is False
    )


def test_summarise_scores_reports_quantiles_not_values():
    designs = [design_with(f"d{i}", interface_pae=float(i)) for i in range(5)]
    summary = summarise_scores(designs)
    assert summary["n_scored"] == 5
    assert summary[INTERFACE_PAE]["min"] == 0.0
    assert summary[INTERFACE_PAE]["median"] == 2.0
    assert summary[INTERFACE_PAE]["max"] == 4.0
    assert "values" not in summary[INTERFACE_PAE]


def test_summarise_scores_handles_an_empty_population():
    assert summarise_scores([]) == {"n_scored": 0}
    assert summarise_scores([design_with("d", scored=False)]) == {"n_scored": 0}
