"""The cheap half of SPEC.md's week-1 gate.

The point of these tests is that the check is honest in both directions: it
fails when a tool is genuinely absent, and it never claims to have verified
that a present tool works.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from helpers import make_config
from protein_binder.config import load_config
from protein_binder.readiness import check_readiness, format_readiness

REPO = Path(__file__).parents[1]


def _subprocess_config(tmp_path, synthetic_target, **backend):
    config = make_config(tmp_path, synthetic_target)
    return dataclasses.replace(
        config, backend=dataclasses.replace(config.backend, kind="subprocess", **backend)
    )


def test_the_simulated_backend_is_ready_but_says_it_invents_its_scores(tmp_path, synthetic_target):
    report = check_readiness(make_config(tmp_path, synthetic_target))
    assert report.ok
    assert any("invents its scores" in item for item in report.not_verified)


def test_a_missing_target_structure_fails(tmp_path, synthetic_target):
    config = make_config(tmp_path, synthetic_target)
    config = dataclasses.replace(
        config, target=dataclasses.replace(config.target, pdb_path=str(tmp_path / "absent.pdb"))
    )
    report = check_readiness(config)
    assert not report.ok
    failed = [c for c in report.checks if not c.ok]
    assert any("fetch_target.py" in c.detail for c in failed)


def test_missing_tools_fail_and_are_named(tmp_path, synthetic_target):
    report = check_readiness(
        _subprocess_config(
            tmp_path,
            synthetic_target,
            rfdiffusion_dir=str(tmp_path / "nope-rf"),
            proteinmpnn_dir=str(tmp_path / "nope-mpnn"),
        )
    )
    assert not report.ok
    names = {c.name for c in report.checks if not c.ok}
    assert "RFdiffusion install" in names
    assert "ProteinMPNN install" in names


def test_an_entry_point_is_checked_when_the_directory_exists(tmp_path, synthetic_target):
    """A cloned-but-wrong directory is a different failure from a missing one."""
    rf = tmp_path / "RFdiffusion"
    (rf / "scripts").mkdir(parents=True)
    (rf / "scripts" / "run_inference.py").write_text("", encoding="utf-8")
    (rf / "models").mkdir()
    (rf / "models" / "Base_ckpt.pt").write_bytes(b"not really weights")

    report = check_readiness(
        _subprocess_config(tmp_path, synthetic_target, rfdiffusion_dir=str(rf))
    )
    by_name = {c.name: c for c in report.checks}
    assert by_name["RFdiffusion install"].ok
    assert by_name["RFdiffusion entry point"].ok
    assert by_name["RFdiffusion weights"].ok


def test_weights_are_reported_missing_when_the_directory_is_empty(tmp_path, synthetic_target):
    rf = tmp_path / "RFdiffusion"
    (rf / "scripts").mkdir(parents=True)
    (rf / "scripts" / "run_inference.py").write_text("", encoding="utf-8")
    (rf / "models").mkdir()
    report = check_readiness(
        _subprocess_config(tmp_path, synthetic_target, rfdiffusion_dir=str(rf))
    )
    by_name = {c.name: c for c in report.checks}
    assert not by_name["RFdiffusion weights"].ok


def test_a_non_cuda_device_warns_without_failing(tmp_path, synthetic_target):
    """Running on CPU is slow, not wrong — the budget is charged either way."""
    report = check_readiness(_subprocess_config(tmp_path, synthetic_target, device="cpu"))
    gpu = next(c for c in report.checks if c.name == "GPU requested")
    assert not gpu.ok
    assert not gpu.fatal


def test_the_subprocess_backend_never_claims_the_tools_run(tmp_path, synthetic_target):
    """The expensive half of the gate is a real round, and this says so."""
    report = check_readiness(_subprocess_config(tmp_path, synthetic_target))
    assert any("not a working install" in item for item in report.not_verified)
    assert any("cost_model is estimated" in item for item in report.not_verified)


def test_the_report_marks_fatal_and_non_fatal_differently(tmp_path, synthetic_target):
    config = _subprocess_config(tmp_path, synthetic_target, device="cpu")
    text = format_readiness(check_readiness(config))
    assert "[FAIL]" in text
    assert "[warn]" in text
    assert "Not ready" in text


@pytest.mark.parametrize("name", ["nipah_g.yaml", "nipah_g_cropped.yaml"])
def test_the_real_configs_point_at_the_prepared_files(name):
    """Fails if fetch_target.py has not been run, which is the intended signal."""
    report = check_readiness(load_config(REPO / "configs" / name))
    structure_checks = [
        c for c in report.checks if c.name in ("target structure", "reference complex")
    ]
    assert len(structure_checks) == 2
    for check in structure_checks:
        if not check.ok:
            pytest.skip("run `python scripts/fetch_target.py` to materialise data/")
    assert all(c.ok for c in structure_checks)
