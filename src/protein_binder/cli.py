"""Command line entry point.

``pbd run`` is one arm at one seed; ``pbd matrix`` is the nine-run grid SPEC.md
calls the minimum. Everything else reads finished runs off disk, so the
analysis can be re-derived from the committed decision logs without re-running
anything.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .analysis.results import build_results, format_results_markdown, per_run_markdown
from .analysis.retrospective import (
    format_retrospective_markdown,
    read_released_designs,
    score_released_designs,
)
from .analysis.taxonomy import DetectorSettings, classify_run, format_taxonomy_markdown
from .arms import run_arm
from .config import load_config
from .filters import PUBLISHED_SETS, get_threshold_set
from .hotspots import define_hotspots, write_definition
from .preflight import format_preflight, preflight
from .readiness import check_readiness, format_readiness
from .runstore import RunStore, iter_runs

ARMS = ("fixed", "agent", "random")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "handler", None):
        parser.print_help()
        return 2
    try:
        return int(args.handler(args) or 0)
    except KeyboardInterrupt:  # pragma: no cover - interactive
        print("interrupted", file=sys.stderr)
        return 130
    except (ValueError, KeyError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pbd",
        description="Agentic protein binder design: pipeline, arms and analysis.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="run one arm at one seed")
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--arm", required=True, choices=ARMS)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--runs-dir", type=Path, default=None)
    run.add_argument("--quiet", action="store_true", help="suppress per-round progress")
    run.set_defaults(handler=_cmd_run)

    matrix = sub.add_parser("matrix", help="run every arm at every seed")
    matrix.add_argument("--config", required=True, type=Path)
    matrix.add_argument("--arms", default=",".join(ARMS))
    matrix.add_argument("--seeds", default="0,1,2")
    matrix.add_argument("--runs-dir", type=Path, default=None)
    matrix.add_argument("--quiet", action="store_true")
    matrix.set_defaults(handler=_cmd_matrix)

    analyze = sub.add_parser("analyze", help="build the results table from finished runs")
    analyze.add_argument("--runs-dir", type=Path, default=Path("runs"))
    analyze.add_argument("--out", type=Path, default=None, help="write markdown here")
    analyze.add_argument("--json", type=Path, default=None, help="write the raw table here")
    analyze.add_argument("--baseline", default="fixed")
    analyze.set_defaults(handler=_cmd_analyze)

    taxonomy = sub.add_parser("taxonomy", help="classify decision logs into the taxonomy")
    taxonomy.add_argument("--runs-dir", type=Path, default=Path("runs"))
    taxonomy.add_argument("--out", type=Path, default=None)
    taxonomy.add_argument("--json", type=Path, default=None)
    taxonomy.add_argument("--reachable-margin", type=float, default=4.0)
    taxonomy.add_argument("--dead-margin", type=float, default=6.0)
    taxonomy.add_argument("--patience-rounds", type=int, default=3)
    taxonomy.set_defaults(handler=_cmd_taxonomy)

    hotspots = sub.add_parser(
        "hotspots", help="define hotspots by contact distance in a reference complex"
    )
    hotspots.add_argument("--complex", required=True, type=Path, dest="complex_path")
    hotspots.add_argument("--target-chain", required=True)
    hotspots.add_argument("--binder-chain", required=True)
    hotspots.add_argument("--cutoff", type=float, default=5.0)
    hotspots.add_argument("--max-residues", type=int, default=None)
    hotspots.add_argument("--out", type=Path, default=None)
    hotspots.set_defaults(handler=_cmd_hotspots)

    chk = sub.add_parser(
        "check",
        help="check that the tools and data files a config names actually exist",
    )
    chk.add_argument("--config", required=True, type=Path)
    chk.add_argument("--out", type=Path, default=None)
    chk.add_argument("--json", type=Path, default=None)
    chk.set_defaults(handler=_cmd_check)

    pre = sub.add_parser(
        "preflight",
        help="check a config's budget against its round size before spending anything",
    )
    pre.add_argument("--config", required=True, type=Path)
    pre.add_argument("--out", type=Path, default=None)
    pre.add_argument("--json", type=Path, default=None)
    pre.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero if the pre-flight reports any warning",
    )
    pre.set_defaults(handler=_cmd_preflight)

    retro = sub.add_parser(
        "retrospective",
        help="compare filter verdicts against published experimental results",
    )
    retro.add_argument(
        "--designs",
        required=True,
        type=Path,
        help="CSV of released designs with their published outcomes",
    )
    retro.add_argument(
        "--scores",
        required=True,
        type=Path,
        help=(
            "JSON mapping design_id to the five complex scores. Produced by folding the "
            "released sequences; see docs/retrospective.md for why that is a separate step."
        ),
    )
    retro.add_argument("--threshold-set", default="default")
    retro.add_argument(
        "--model", default="unknown", help="which refolding model produced the scores"
    )
    retro.add_argument("--id-column", default="design_id")
    retro.add_argument("--sequence-column", default="sequence")
    retro.add_argument("--binds-column", default="binds")
    retro.add_argument("--measurement-column", default=None)
    retro.add_argument("--out", type=Path, default=None)
    retro.add_argument("--json", type=Path, default=None)
    retro.set_defaults(handler=_cmd_retrospective)

    rerun = sub.add_parser(
        "rerun-backbone",
        help="confirm a premature-abandonment candidate by re-running one backbone",
    )
    rerun.add_argument("--run", required=True, type=Path, help="path to a finished run directory")
    rerun.add_argument("--backbone", required=True)
    rerun.add_argument("--count", type=int, default=32)
    rerun.add_argument("--temperature", type=float, default=None)
    rerun.add_argument("--out-dir", type=Path, default=None)
    rerun.set_defaults(handler=_cmd_rerun_backbone)

    thresholds = sub.add_parser("thresholds", help="list the published threshold sets")
    thresholds.set_defaults(handler=_cmd_thresholds)

    serve = sub.add_parser("serve", help="run the MCP server over stdio")
    serve.add_argument("--config", required=True, type=Path)
    serve.add_argument("--seed", type=int, default=0)
    serve.add_argument("--runs-dir", type=Path, default=None)
    serve.set_defaults(handler=_cmd_serve)

    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    result = run_arm(
        config,
        arm=args.arm,
        seed=args.seed,
        base_dir=args.runs_dir,
        progress=not args.quiet,
    )
    metrics = result.report["metrics"]
    print(
        f"{result.run_id}: {metrics['n_passing']} passing in {metrics['gpu_seconds']:.0f} "
        f"GPU-seconds ({metrics['passing_per_gpu_hour']:.2f} per GPU-hour), "
        f"{metrics['diversity_clusters']} backbone cluster(s)"
    )
    print(f"run directory: {result.store.root}")
    return 0


def _cmd_matrix(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        raise ValueError(f"unknown arm(s) {unknown}; choose from {list(ARMS)}")

    runs_dir = args.runs_dir or Path(config.runs_dir)
    for seed in seeds:
        for arm in arms:
            result = run_arm(config, arm=arm, seed=seed, base_dir=runs_dir, progress=not args.quiet)
            metrics = result.report["metrics"]
            print(
                f"{arm} seed {seed}: {metrics['n_passing']} passing, "
                f"{metrics['passing_per_gpu_hour']:.2f}/GPU-h, "
                f"{metrics['diversity_clusters']} cluster(s)",
                flush=True,
            )
    print(f"\n{len(arms) * len(seeds)} runs under {runs_dir}")
    print("next: pbd analyze --runs-dir", runs_dir)
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    table = build_results(args.runs_dir, baseline=args.baseline)
    markdown = format_results_markdown(table) + "\n## Every run\n\n" + per_run_markdown(table)
    _emit(markdown, args.out)
    if args.json:
        _write_json(args.json, table.to_dict())
    return 0


def _cmd_taxonomy(args: argparse.Namespace) -> int:
    settings = DetectorSettings(
        reachable_margin=args.reachable_margin,
        dead_margin=args.dead_margin,
        patience_rounds=args.patience_rounds,
    )
    reports = [classify_run(store, settings=settings) for store in iter_runs(args.runs_dir)]
    if not reports:
        print(f"no runs found under {args.runs_dir}", file=sys.stderr)
        return 1
    _emit(format_taxonomy_markdown(reports, settings=settings), args.out)
    if args.json:
        _write_json(
            args.json,
            {"settings": settings.to_dict(), "runs": [r.to_dict() for r in reports]},
        )
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    report = check_readiness(load_config(args.config))
    _emit(format_readiness(report), args.out)
    if args.json:
        _write_json(args.json, report.to_dict())
    return 0 if report.ok else 1


def _cmd_preflight(args: argparse.Namespace) -> int:
    report = preflight(load_config(args.config))
    _emit(format_preflight(report), args.out)
    if args.json:
        _write_json(args.json, report.to_dict())
    return 1 if (args.strict and report.warnings) else 0


def _cmd_retrospective(args: argparse.Namespace) -> int:
    from .types import ComplexScores

    designs = read_released_designs(
        args.designs,
        id_column=args.id_column,
        sequence_column=args.sequence_column,
        binds_column=args.binds_column,
        measurement_column=args.measurement_column,
    )
    raw = json.loads(args.scores.read_text(encoding="utf-8"))
    required = {"plddt", "ptm", "iptm", "interface_pae", "binder_rmsd"}
    scores: dict[str, ComplexScores] = {}
    for design_id, payload in raw.items():
        missing = required - set(payload)
        if missing:
            raise ValueError(
                f"scores for {design_id} are missing {sorted(missing)}. Released designs have "
                "no design backbone, so binder_rmsd cannot be computed for them — see "
                "docs/retrospective.md."
            )
        scores[design_id] = ComplexScores(
            plddt=float(payload["plddt"]),
            ptm=float(payload["ptm"]),
            iptm=float(payload["iptm"]),
            interface_pae=float(payload["interface_pae"]),
            binder_rmsd=float(payload["binder_rmsd"]),
            model=str(payload.get("model", args.model)),
        )

    report = score_released_designs(
        designs, scores, get_threshold_set(args.threshold_set), model=args.model
    )
    _emit(format_retrospective_markdown(report), args.out)
    if args.json:
        _write_json(args.json, report.to_dict())
    return 0


def _cmd_rerun_backbone(args: argparse.Namespace) -> int:
    from .analysis.counterfactual import rerun_backbone

    run_dir = args.run.resolve()
    store = RunStore.open(run_dir.parent, run_dir.name)
    result = rerun_backbone(
        store,
        args.backbone,
        count=args.count,
        temperature=args.temperature,
        out_dir=args.out_dir,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


def _cmd_hotspots(args: argparse.Namespace) -> int:
    definition = define_hotspots(
        args.complex_path,
        target_chain=args.target_chain,
        binder_chain=args.binder_chain,
        cutoff=args.cutoff,
        max_residues=args.max_residues,
    )
    print(definition.to_yaml_fragment())
    if args.out:
        path = write_definition(definition, args.out)
        print(f"definition written to {path}", file=sys.stderr)
    return 0


def _cmd_thresholds(args: argparse.Namespace) -> int:
    for name, thresholds in PUBLISHED_SETS.items():
        mark = "verified" if thresholds.verified else "UNVERIFIED"
        print(f"{name} [{mark}]")
        for key, value in thresholds.to_dict().items():
            if key.startswith(("max_", "min_")) and value is not None:
                source = thresholds.sources.get(_filter_for(key), "")
                print(f"  {key}: {value}  ({source})")
        if thresholds.notes:
            print(f"  note: {thresholds.notes}")
        print()
    return 0


def _filter_for(key: str) -> str:
    return {
        "max_interface_pae": "interface_pae",
        "max_binder_rmsd": "self_consistency_rmsd",
        "min_ptm": "ptm",
        "min_iptm": "iptm",
        "min_plddt": "plddt",
    }.get(key, key)


def _cmd_serve(args: argparse.Namespace) -> int:
    from .mcp_server import build_server

    server = build_server(args.config, seed=args.seed, runs_dir=args.runs_dir)
    server.run()
    return 0


def _emit(text: str, out: Path | None) -> None:
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"written to {out}", file=sys.stderr)
    else:
        print(text)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"written to {path}", file=sys.stderr)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
