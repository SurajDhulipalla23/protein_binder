"""Analysis: the results table, the failure taxonomy, the retrospective check."""

from __future__ import annotations

from .results import ArmSummary, ResultsTable, build_results, format_results_markdown
from .retrospective import RetrospectiveReport, score_released_designs
from .taxonomy import FailureMode, Finding, TaxonomyReport, classify_run

__all__ = [
    "ArmSummary",
    "FailureMode",
    "Finding",
    "ResultsTable",
    "RetrospectiveReport",
    "TaxonomyReport",
    "build_results",
    "classify_run",
    "format_results_markdown",
    "score_released_designs",
]
