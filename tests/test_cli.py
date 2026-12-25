"""The command line.

Thin, but it is how the matrix is run and how the analysis is re-derived, so
the argument plumbing and the exit codes are worth holding still.
"""

from __future__ import annotations

import json

import pytest
import yaml

from helpers import make_config
from protein_binder.cli import main


@pytest.fixture
def config_file(tmp_path, synthetic_target):
    config = make_config(tmp_path, synthetic_target)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config.to_dict()), encoding="utf-8")
    return path


def test_no_command_prints_help(capsys):
    assert main([]) == 2
    assert "usage:" in capsys.readouterr().out


def test_thresholds_lists_the_published_sets_and_flags_them_unverified(capsys):
    assert main(["thresholds"]) == 0
    out = capsys.readouterr().out
    assert "bennett_ipae" in out
    assert "UNVERIFIED" in out
    assert "biorxiv" in out


def test_run_then_analyze_then_taxonomy(tmp_path, config_file, capsys):
    runs = tmp_path / "runs"
    assert (
        main(
            [
                "run",
                "--config",
                str(config_file),
                "--arm",
                "agent",
                "--seed",
                "0",
                "--runs-dir",
                str(runs),
                "--quiet",
            ]
        )
        == 0
    )
    assert "passing in" in capsys.readouterr().out

    results_json = tmp_path / "results.json"
    assert main(["analyze", "--runs-dir", str(runs), "--json", str(results_json)]) == 0
    assert "Passing / GPU-hour" in capsys.readouterr().out
    table = json.loads(results_json.read_text(encoding="utf-8"))
    assert table["arms"][0]["arm"] == "agent"
    assert any("simulated backend" in w for w in table["warnings"])

    taxonomy_json = tmp_path / "taxonomy.json"
    assert main(["taxonomy", "--runs-dir", str(runs), "--json", str(taxonomy_json)]) == 0
    assert "Failure taxonomy" in capsys.readouterr().out
    payload = json.loads(taxonomy_json.read_text(encoding="utf-8"))
    assert payload["runs"][0]["score_reading"] is True
    assert "reachable_margin" in payload["settings"]


def test_matrix_runs_every_arm_at_every_seed(tmp_path, config_file, capsys):
    runs = tmp_path / "runs"
    assert (
        main(
            [
                "matrix",
                "--config",
                str(config_file),
                "--arms",
                "fixed,agent",
                "--seeds",
                "0,1",
                "--runs-dir",
                str(runs),
                "--quiet",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "4 runs under" in out
    assert len(list(runs.iterdir())) == 4


def test_matrix_rejects_an_unknown_arm(tmp_path, config_file, capsys):
    assert main(["matrix", "--config", str(config_file), "--arms", "fixed,magic"]) == 1
    assert "unknown arm" in capsys.readouterr().err


def test_output_can_be_written_to_a_file(tmp_path, config_file, capsys):
    runs = tmp_path / "runs"
    main(
        ["run", "--config", str(config_file), "--arm", "fixed", "--runs-dir", str(runs), "--quiet"]
    )
    capsys.readouterr()
    out = tmp_path / "nested" / "results.md"
    assert main(["analyze", "--runs-dir", str(runs), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# Results")


def test_taxonomy_on_an_empty_directory_exits_nonzero(tmp_path, capsys):
    assert main(["taxonomy", "--runs-dir", str(tmp_path / "nothing")]) == 1
    assert "no runs found" in capsys.readouterr().err


def test_hotspots_prints_a_pasteable_block(tmp_path, synthetic_complex, capsys):
    out = tmp_path / "hotspots.json"
    assert (
        main(
            [
                "hotspots",
                "--complex",
                str(synthetic_complex),
                "--target-chain",
                "A",
                "--binder-chain",
                "B",
                "--cutoff",
                "8.0",
                "--max-residues",
                "4",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert "hotspots: [" in captured.out
    assert out.exists()
    assert len(json.loads(out.read_text(encoding="utf-8"))["residues"]) == 4


def test_a_bad_config_path_is_an_error_not_a_traceback(capsys):
    assert main(["run", "--config", "/nope/missing.yaml", "--arm", "fixed"]) == 1
    assert "error:" in capsys.readouterr().err


def test_rerun_backbone_reports_json(tmp_path, config_file, capsys):
    runs = tmp_path / "runs"
    main(
        ["run", "--config", str(config_file), "--arm", "fixed", "--runs-dir", str(runs), "--quiet"]
    )
    capsys.readouterr()
    run_dir = next(iter(runs.iterdir()))
    backbone = sorted(p.stem for p in (run_dir / "backbones").glob("*.pdb"))[0]
    assert (
        main(["rerun-backbone", "--run", str(run_dir), "--backbone", backbone, "--count", "4"]) == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["backbone_id"] == backbone
    assert payload["n_designs"] == 4


def test_retrospective_compares_verdicts_against_published_outcomes(tmp_path, capsys):
    designs = tmp_path / "released.csv"
    designs.write_text(
        "design_id,sequence,binds\nd1,ACDEFGHIK,yes\nd2,ACDEFGHIL,no\nd3,ACDEFGHIM,yes\n",
        encoding="utf-8",
    )
    scores = tmp_path / "scores.json"
    scores.write_text(
        json.dumps(
            {
                "d1": {
                    "plddt": 90,
                    "ptm": 0.8,
                    "iptm": 0.7,
                    "interface_pae": 5.0,
                    "binder_rmsd": 1.0,
                },
                "d2": {
                    "plddt": 90,
                    "ptm": 0.8,
                    "iptm": 0.7,
                    "interface_pae": 22.0,
                    "binder_rmsd": 1.0,
                },
                "d3": {
                    "plddt": 90,
                    "ptm": 0.8,
                    "iptm": 0.7,
                    "interface_pae": 25.0,
                    "binder_rmsd": 1.0,
                },
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "retro.json"
    assert (
        main(
            [
                "retrospective",
                "--designs",
                str(designs),
                "--scores",
                str(scores),
                "--model",
                "boltz2",
                "--json",
                str(out),
            ]
        )
        == 0
    )
    assert "Retrospective check" in capsys.readouterr().out
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["overall"]["true_positive"] == 1
    assert payload["overall"]["false_negative"] == 1
    assert payload["overall"]["true_negative"] == 1


def test_retrospective_explains_a_missing_score_rather_than_crashing(tmp_path, capsys):
    """Released designs have no design backbone, so binder_rmsd is the usual gap."""
    designs = tmp_path / "released.csv"
    designs.write_text("design_id,sequence,binds\nd1,ACDEF,yes\n", encoding="utf-8")
    scores = tmp_path / "scores.json"
    scores.write_text(
        json.dumps({"d1": {"plddt": 90, "ptm": 0.8, "iptm": 0.7, "interface_pae": 5.0}}),
        encoding="utf-8",
    )
    assert main(["retrospective", "--designs", str(designs), "--scores", str(scores)]) == 1
    err = capsys.readouterr().err
    assert "binder_rmsd" in err
    assert "docs/retrospective.md" in err
