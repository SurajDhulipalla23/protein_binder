"""Shared fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from helpers import make_config
from protein_binder.config import RunConfig

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture(scope="session")
def synthetic_target() -> Path:
    path = FIXTURES / "synthetic_target.pdb"
    if not path.exists():  # pragma: no cover - regenerate with scripts/make_fixtures.py
        pytest.skip("run scripts/make_fixtures.py to generate the structure fixtures")
    return path


@pytest.fixture(scope="session")
def synthetic_complex() -> Path:
    path = FIXTURES / "synthetic_reference_complex.pdb"
    if not path.exists():  # pragma: no cover
        pytest.skip("run scripts/make_fixtures.py to generate the structure fixtures")
    return path


@pytest.fixture(scope="session")
def filter_cases() -> dict[str, Any]:
    return json.loads((FIXTURES / "filter_cases.json").read_text(encoding="utf-8"))


@pytest.fixture
def config(tmp_path: Path, synthetic_target: Path) -> RunConfig:
    return make_config(tmp_path, synthetic_target)
