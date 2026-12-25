"""Config loading.

The config is what holds the arms comparable, so a typo in it must fail rather
than silently change one arm's conditions.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from helpers import make_config
from protein_binder.config import build_config, load_config, manifest_config


def test_unknown_keys_are_rejected_at_every_level(tmp_path, synthetic_target):
    with pytest.raises(ValueError, match="unknown config keys"):
        make_config(tmp_path, synthetic_target, buget_seconds=100)
    with pytest.raises(ValueError, match="unknown RoundDefaults keys"):
        make_config(tmp_path, synthetic_target, round_defaults={"n_backbone": 4})
    with pytest.raises(ValueError, match="unknown target keys"):
        build_config(
            {
                "target": {
                    "name": "t",
                    "pdb_path": str(synthetic_target),
                    "target_chain": "A",
                    "hotspots": ["A1"],
                    "hotspot": ["A2"],
                }
            },
            base_dir=tmp_path,
        )


def test_hotspots_are_required_with_a_pointer_to_how_to_derive_them(tmp_path, synthetic_target):
    with pytest.raises(ValueError, match="pbd hotspots"):
        build_config(
            {
                "target": {
                    "name": "t",
                    "pdb_path": str(synthetic_target),
                    "target_chain": "A",
                }
            },
            base_dir=tmp_path,
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"budget_seconds": 0}, "budget_seconds must be positive"),
        ({"round_defaults": {"length_min": 80, "length_max": 60}}, "length range"),
        ({"round_defaults": {"temperature": 0.0}}, "temperature must be in"),
        ({"round_defaults": {"n_backbones": 0}}, "counts must be positive"),
        ({"backend": {"kind": "magic"}}, "backend.kind"),
        ({"backend": {"folding_model": "alphafold3"}}, "folding_model"),
        ({"agent": {"policy": "vibes"}}, "agent.policy"),
        ({"threshold_set": "nope"}, "unknown threshold set"),
    ],
)
def test_validation_rejects_impossible_configs(tmp_path, synthetic_target, overrides, message):
    with pytest.raises((ValueError, KeyError), match=message):
        make_config(tmp_path, synthetic_target, **overrides)


def test_a_simulated_run_cannot_claim_measured_timings(tmp_path, synthetic_target):
    """The one inconsistency that would silently invalidate the primary metric."""
    with pytest.raises(ValueError, match="cannot produce measured timings"):
        make_config(
            tmp_path,
            synthetic_target,
            backend={"kind": "simulated"},
            cost_model={"measured": True},
        )


def test_accounting_mode_follows_the_backend(tmp_path, synthetic_target):
    simulated = make_config(tmp_path, synthetic_target)
    assert simulated.accounting_mode == "simulated"
    real = make_config(
        tmp_path,
        synthetic_target,
        backend={
            "kind": "subprocess",
            "rfdiffusion_dir": "x",
            "proteinmpnn_dir": "y",
        },
        cost_model={"measured": True},
    )
    assert real.accounting_mode == "measured"


def test_paths_resolve_relative_to_the_config_file(tmp_path, synthetic_target):
    (tmp_path / "data").mkdir()
    target_copy = tmp_path / "data" / "target.pdb"
    target_copy.write_bytes(synthetic_target.read_bytes())
    config_path = tmp_path / "run.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "target": {
                    "name": "t",
                    "pdb_path": "data/target.pdb",
                    "target_chain": "A",
                    "hotspots": ["A408"],
                }
            }
        ),
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert config.target.pdb_path == str(target_copy)


def test_the_shipped_configs_parse():
    """configs/simulated.yaml is the quick-start path; it must stay loadable."""
    from pathlib import Path

    config = load_config(Path(__file__).parents[1] / "configs" / "simulated.yaml")
    assert config.backend.kind == "simulated"
    assert config.target.hotspots
    assert Path(config.target.pdb_path).exists()


def test_manifest_config_relativises_paths_inside_the_working_directory(
    tmp_path, synthetic_target, monkeypatch
):
    """Committed decision logs must not publish the operator's directory layout."""
    (tmp_path / "data").mkdir()
    target = tmp_path / "data" / "target.pdb"
    target.write_bytes(synthetic_target.read_bytes())
    config = make_config(tmp_path, target)
    monkeypatch.chdir(tmp_path)

    payload = manifest_config(config)
    assert payload["target"]["pdb_path"] == "data/target.pdb"
    assert not payload["target"]["pdb_path"].startswith("/")


def test_manifest_config_leaves_paths_outside_the_working_directory_alone(
    tmp_path, synthetic_target, monkeypatch
):
    config = make_config(tmp_path, synthetic_target)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    payload = manifest_config(config)
    # Mangling it into a ../../.. chain would be worse than leaving it absolute.
    assert Path(payload["target"]["pdb_path"]).is_absolute()


def test_a_run_manifest_records_no_absolute_paths_when_launched_from_the_repo(
    tmp_path, monkeypatch
):
    """The property that keeps committed logs publishable."""
    import shutil

    from protein_binder.arms import run_arm

    repo = Path(__file__).parents[1]
    shutil.copytree(repo / "configs", tmp_path / "configs")
    shutil.copytree(repo / "tests" / "fixtures", tmp_path / "tests" / "fixtures")
    monkeypatch.chdir(tmp_path)

    config = make_config(
        tmp_path,
        Path("tests/fixtures/synthetic_target.pdb").resolve(),
        budget_seconds=400.0,
    )
    result = run_arm(config, arm="fixed", seed=0, base_dir="runs")
    manifest = result.store.read_manifest()
    assert not manifest["config"]["target"]["pdb_path"].startswith("/")
