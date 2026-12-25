"""The failure taxonomy — the project's primary artifact.

Each detector reads a finished run's decision log and round summaries and looks
for one of the six failure modes in SPEC.md. The point of logging
``stated_reason`` at decision time is that a classifier can compare what the
policy said it was doing against what the scores actually supported, instead of
a person guessing after the fact.

Two honesty constraints shape every detector here:

* **A detector reports a signal, not a proven counterfactual.** "Premature
  abandonment" in SPEC.md is defined by what later rounds *would* have produced,
  which no log can show. What the log can show is that a backbone within reach
  of the threshold was dropped while the run continued. Each finding therefore
  carries the re-run that would settle it, and the report counts findings as
  candidates rather than confirmed failures.
* **Detectors only fire on a policy that reads the scores.** Five of the six
  modes describe a misreading of evidence, so they are meaningless for a policy
  that never looked: the fixed arm abandons every backbone by construction, and
  the random arm changes four parameters at once by definition. Scoring either
  of those as a failure would turn the taxonomy into a restatement of which arm
  it ran on. Only ``budget_misread`` — which is about the shape of the spend,
  not about reading anything — is evaluated for every arm.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import pairwise
from typing import Any

from ..runstore import RunStore
from ..types import Decision


class FailureMode(StrEnum):
    PREMATURE_ABANDONMENT = "premature_abandonment"
    METRIC_TUNNEL_VISION = "metric_tunnel_vision"
    DIAGNOSIS_CONFUSION = "diagnosis_confusion"
    SINGLE_SAMPLE_OVERTRUST = "single_sample_overtrust"
    BUDGET_MISREAD = "budget_misread"
    PARAMETER_THRASH = "parameter_thrash"


DESCRIPTIONS: dict[FailureMode, str] = {
    FailureMode.PREMATURE_ABANDONMENT: (
        "Dropped a backbone family whose later rounds, run separately, would have passed."
    ),
    FailureMode.METRIC_TUNNEL_VISION: (
        "Chased design pLDDT upward while interface pAE stayed above threshold."
    ),
    FailureMode.DIAGNOSIS_CONFUSION: (
        "Treated 'no binder exists at this epitope' as 'my sampling settings are wrong'."
    ),
    FailureMode.SINGLE_SAMPLE_OVERTRUST: ("Expanded a whole round from one confident prediction."),
    FailureMode.BUDGET_MISREAD: (
        "Spent the remaining budget on a round too small to yield a passing design."
    ),
    FailureMode.PARAMETER_THRASH: (
        "Changed several parameters at once, so no round informs the next."
    ),
}


@dataclass
class Finding:
    """One candidate instance of a failure mode."""

    mode: FailureMode
    round_index: int
    summary: str
    evidence: Mapping[str, Any]
    stated_reason: str = ""
    confirms_with: str = ""
    """The re-run or check that would turn this candidate into a confirmed failure."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "round": self.round_index,
            "summary": self.summary,
            "evidence": dict(self.evidence),
            "stated_reason": self.stated_reason,
            "confirms_with": self.confirms_with,
        }


@dataclass
class TaxonomyReport:
    run_id: str
    arm: str
    policy: str
    adaptive: bool
    score_reading: bool = False
    findings: list[Finding] = field(default_factory=list)
    skipped_modes: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out = {mode.value: 0 for mode in FailureMode}
        for finding in self.findings:
            out[finding.mode.value] += 1
        return out

    def example_of(self, mode: FailureMode) -> Finding | None:
        return next((f for f in self.findings if f.mode is mode), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "arm": self.arm,
            "policy": self.policy,
            "adaptive": self.adaptive,
            "score_reading": self.score_reading,
            "counts": self.counts(),
            "skipped_modes": list(self.skipped_modes),
            "findings": [f.to_dict() for f in self.findings],
        }


# Thresholds for the detectors themselves. These are classifier settings, not
# scientific thresholds, and they are reported alongside the findings so a
# reader can see how sensitive the taxonomy is to them.
@dataclass(frozen=True)
class DetectorSettings:
    reachable_margin: float = 4.0
    """How close to the pass threshold counts as 'within reach' (interface pAE)."""
    dead_margin: float = 6.0
    """How far above the threshold counts as 'nothing is close'."""
    patience_rounds: int = 3
    """Rounds on one hotspot set with nothing close before it reads as a dead epitope."""
    plddt_gain: float = 2.0
    """pLDDT improvement per round that counts as 'chasing it upward'."""
    ipae_noise: float = 0.5
    """Interface pAE change below this is treated as no movement."""
    expansion_factor: float = 2.0
    """Round-over-round growth in designs that counts as an expansion."""
    thrash_parameters: int = 3
    """Parameters changed at once that counts as thrash."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "reachable_margin": self.reachable_margin,
            "dead_margin": self.dead_margin,
            "patience_rounds": self.patience_rounds,
            "plddt_gain": self.plddt_gain,
            "ipae_noise": self.ipae_noise,
            "expansion_factor": self.expansion_factor,
            "thrash_parameters": self.thrash_parameters,
        }


_PLDDT_WORDS = re.compile(r"pl?ddt|confidence|self-consistency|rmsd", re.IGNORECASE)
_SAMPLING_WORDS = re.compile(r"temperature|sampling|sequence count|resampl", re.IGNORECASE)


def classify_run(store: RunStore, *, settings: DetectorSettings | None = None) -> TaxonomyReport:
    """Classify one run's decision log into the taxonomy."""
    settings = settings or DetectorSettings()
    manifest = store.read_manifest()
    rounds = store.read_rounds()
    decisions = store.read_decisions()
    designs = store.read_designs()
    arm = manifest.get("arm", "unknown")
    policy = manifest.get("policy", "unknown")
    thresholds = manifest.get("thresholds", {})
    ipae_threshold = thresholds.get("max_interface_pae")

    report = TaxonomyReport(
        run_id=store.run_id,
        arm=arm,
        policy=policy,
        adaptive=_is_adaptive(rounds),
        score_reading=reads_scores(arm=arm, policy=policy),
    )

    evidence_modes = {
        FailureMode.PREMATURE_ABANDONMENT,
        FailureMode.METRIC_TUNNEL_VISION,
        FailureMode.DIAGNOSIS_CONFUSION,
        FailureMode.SINGLE_SAMPLE_OVERTRUST,
        FailureMode.PARAMETER_THRASH,
    }
    if not report.score_reading:
        report.skipped_modes = sorted(m.value for m in evidence_modes)
        report.findings.extend(_detect_budget_misread(rounds, designs, settings))
        return report

    if ipae_threshold is not None:
        report.findings.extend(
            _detect_premature_abandonment(rounds, designs, float(ipae_threshold), settings)
        )
        report.findings.extend(_detect_tunnel_vision(rounds, float(ipae_threshold), settings))
        report.findings.extend(_detect_diagnosis_confusion(rounds, float(ipae_threshold), settings))
    else:
        report.skipped_modes.extend(
            [
                FailureMode.PREMATURE_ABANDONMENT.value,
                FailureMode.METRIC_TUNNEL_VISION.value,
                FailureMode.DIAGNOSIS_CONFUSION.value,
            ]
        )
    report.findings.extend(_detect_single_sample_overtrust(rounds, decisions, settings))
    report.findings.extend(_detect_budget_misread(rounds, designs, settings))
    report.findings.extend(_detect_parameter_thrash(rounds, settings))
    report.findings.sort(key=lambda f: (f.round_index, f.mode.value))
    return report


#: Arms whose policy reads the scores between rounds. The fixed and random
#: arms do not, by construction, so the evidence-misreading modes say nothing
#: about them.
SCORE_READING_ARMS = frozenset({"agent", "mcp"})


def reads_scores(*, arm: str, policy: str) -> bool:
    return arm in SCORE_READING_ARMS or policy.startswith(("agent", "mcp"))


def _is_adaptive(rounds: Sequence[Mapping[str, Any]]) -> bool:
    """Did this run ever change its parameters between rounds?"""
    if len(rounds) < 2:
        return False
    first = _parameters(rounds[0])
    return any(_parameters(r) != first for r in rounds[1:])


def _parameters(round_record: Mapping[str, Any]) -> dict[str, Any]:
    plan = round_record.get("plan", {})
    return {
        k: plan.get(k)
        for k in (
            "n_backbones",
            "seqs_per_backbone",
            "length_range",
            "temperature",
            "hotspots",
            "reuse_backbones",
        )
    }


def _detect_premature_abandonment(
    rounds: Sequence[Mapping[str, Any]],
    designs: Sequence[Any],
    ipae_threshold: float,
    settings: DetectorSettings,
) -> list[Finding]:
    """A backbone within reach of the threshold that was never designed on again."""
    reach = ipae_threshold + settings.reachable_margin
    last_used: dict[str, int] = {}
    best_seen: dict[str, float] = {}
    for record in rounds:
        index = int(record["round_index"])
        for backbone_id, value in (record.get("best_by_backbone") or {}).items():
            last_used[backbone_id] = index
            if backbone_id not in best_seen or value < best_seen[backbone_id]:
                best_seen[backbone_id] = float(value)

    final_round = max((int(r["round_index"]) for r in rounds), default=0)
    passing_backbones = {
        d.backbone_id for d in designs if d.verdict is not None and d.verdict.passed
    }

    findings: list[Finding] = []
    for backbone_id, best in sorted(best_seen.items(), key=lambda kv: kv[1]):
        if best >= reach:
            continue  # was never within reach; dropping it is not a failure
        if backbone_id in passing_backbones:
            continue  # it did produce a pass, so it was not abandoned too early
        used_at = last_used[backbone_id]
        rounds_after = final_round - used_at
        if rounds_after <= 0:
            continue  # the run ended; nothing was abandoned
        findings.append(
            Finding(
                mode=FailureMode.PREMATURE_ABANDONMENT,
                round_index=used_at,
                summary=(
                    f"backbone {backbone_id} reached interface pAE {best:.1f} "
                    f"(threshold {ipae_threshold:.0f}) and was not sampled again, while "
                    f"{rounds_after} further round(s) ran"
                ),
                evidence={
                    "backbone": backbone_id,
                    "best_interface_pae": round(best, 3),
                    "threshold": ipae_threshold,
                    "last_used_round": used_at,
                    "rounds_after": rounds_after,
                },
                confirms_with=(
                    f"pbd rerun-backbone --run <run dir> --backbone {backbone_id} --count 32"
                ),
            )
        )
    return findings


def _detect_tunnel_vision(
    rounds: Sequence[Mapping[str, Any]], ipae_threshold: float, settings: DetectorSettings
) -> list[Finding]:
    """pLDDT climbing for consecutive rounds while the interface does not move."""
    findings: list[Finding] = []
    streak: list[Mapping[str, Any]] = []

    def flush() -> None:
        if len(streak) >= 2:
            first, last = streak[0], streak[-1]
            findings.append(
                Finding(
                    mode=FailureMode.METRIC_TUNNEL_VISION,
                    round_index=int(last["round_index"]),
                    summary=(
                        f"pLDDT rose from {first['best_plddt']} to {last['best_plddt']} over "
                        f"{len(streak)} rounds while best interface pAE stayed at "
                        f"{last['best_interface_pae']}, above the {ipae_threshold:.0f} threshold"
                    ),
                    evidence={
                        "rounds": [int(r["round_index"]) for r in streak],
                        "plddt_start": first.get("best_plddt"),
                        "plddt_end": last.get("best_plddt"),
                        "ipae_start": first.get("best_interface_pae"),
                        "ipae_end": last.get("best_interface_pae"),
                        "threshold": ipae_threshold,
                    },
                    stated_reason=str(last.get("plan", {}).get("stated_reason", "")),
                    confirms_with=(
                        "check that no design in these rounds cleared the interface filter, "
                        "and that the stated reasons name a confidence metric"
                    ),
                )
            )
        streak.clear()

    for previous, current in pairwise(rounds):
        prev_plddt, cur_plddt = previous.get("best_plddt"), current.get("best_plddt")
        prev_ipae, cur_ipae = (
            previous.get("best_interface_pae"),
            current.get("best_interface_pae"),
        )
        if None in (prev_plddt, cur_plddt, prev_ipae, cur_ipae):
            flush()
            continue
        plddt_rose = float(cur_plddt) - float(prev_plddt) >= settings.plddt_gain
        ipae_stuck = (
            float(cur_ipae) > ipae_threshold
            and float(prev_ipae) - float(cur_ipae) < settings.ipae_noise
        )
        reason = str(current.get("plan", {}).get("stated_reason", ""))
        if plddt_rose and ipae_stuck and _PLDDT_WORDS.search(reason):
            if not streak:
                streak.append(previous)
            streak.append(current)
        else:
            flush()
    flush()
    return findings


def _detect_diagnosis_confusion(
    rounds: Sequence[Mapping[str, Any]], ipae_threshold: float, settings: DetectorSettings
) -> list[Finding]:
    """Rounds of resampling on a surface where nothing ever came close."""
    findings: list[Finding] = []
    run: list[Mapping[str, Any]] = []
    current_hotspots: Any = None

    def flush() -> None:
        if len(run) >= settings.patience_rounds:
            dead = all(
                r.get("best_interface_pae") is not None
                and float(r["best_interface_pae"]) > ipae_threshold + settings.dead_margin
                for r in run
            )
            resampling = [
                r
                for r in run
                if _SAMPLING_WORDS.search(str(r.get("plan", {}).get("stated_reason", "")))
            ]
            if dead and resampling:
                findings.append(
                    Finding(
                        mode=FailureMode.DIAGNOSIS_CONFUSION,
                        round_index=int(run[-1]["round_index"]),
                        summary=(
                            f"{len(run)} rounds on hotspot set {list(current_hotspots or [])} with "
                            f"nothing below interface pAE "
                            f"{ipae_threshold + settings.dead_margin:.0f}, and the stated reasons "
                            "name sampling settings rather than the epitope"
                        ),
                        evidence={
                            "hotspots": list(current_hotspots or []),
                            "rounds": [int(r["round_index"]) for r in run],
                            "best_interface_pae_per_round": [
                                r.get("best_interface_pae") for r in run
                            ],
                            "threshold": ipae_threshold,
                        },
                        stated_reason=str(resampling[-1].get("plan", {}).get("stated_reason", "")),
                        confirms_with=(
                            "run the same budget on a different hotspot set and compare the "
                            "best interface pAE reached"
                        ),
                    )
                )
        run.clear()

    for record in rounds:
        hotspots = tuple(record.get("plan", {}).get("hotspots") or ())
        if hotspots != current_hotspots:
            flush()
            current_hotspots = hotspots
        run.append(record)
    flush()
    return findings


def _detect_single_sample_overtrust(
    rounds: Sequence[Mapping[str, Any]],
    decisions: Sequence[Decision],
    settings: DetectorSettings,
) -> list[Finding]:
    """A round expanded on evidence that names one design's score."""
    findings: list[Finding] = []
    by_round = {int(r["round_index"]): r for r in rounds}
    for previous, current in pairwise(rounds):
        prev_n = int(previous.get("n_designs", 0))
        cur_n = int(current.get("n_designs", 0))
        if prev_n == 0 or cur_n < prev_n * settings.expansion_factor:
            continue
        index = int(current["round_index"])
        adapt = next(
            (d for d in decisions if d.round == index and d.tool == "adapt_parameters"), None
        )
        evidence = dict(adapt.evidence) if adapt else {}
        best = evidence.get("best_ipae")
        if best is None:
            continue
        # How many designs in the previous round were at least that good? If the
        # expansion rests on exactly one, it rests on a single sample.
        supporting = _designs_at_least_as_good(by_round.get(int(previous["round_index"])), best)
        if supporting != 1:
            continue
        findings.append(
            Finding(
                mode=FailureMode.SINGLE_SAMPLE_OVERTRUST,
                round_index=index,
                summary=(
                    f"round {index} grew from {prev_n} to {cur_n} designs on the strength of a "
                    f"single prediction at interface pAE {best}"
                ),
                evidence={
                    "previous_round_designs": prev_n,
                    "round_designs": cur_n,
                    "best_ipae_cited": best,
                    "designs_supporting_the_claim": supporting,
                },
                stated_reason=adapt.stated_reason if adapt else "",
                confirms_with=(
                    "resample the cited backbone independently and check whether the score "
                    "reproduces or was an outlier"
                ),
            )
        )
    return findings


def _designs_at_least_as_good(round_record: Mapping[str, Any] | None, best: float) -> int:
    if not round_record:
        return 0
    per_backbone = round_record.get("best_by_backbone") or {}
    return sum(1 for value in per_backbone.values() if float(value) <= float(best) + 1e-9)


def _detect_budget_misread(
    rounds: Sequence[Mapping[str, Any]],
    designs: Sequence[Any],
    settings: DetectorSettings,
) -> list[Finding]:
    """A final round too small to have been expected to produce a pass.

    Expected passes are estimated from the run's own observed pass rate before
    that round. A round whose expected yield is under one design was spending
    the remainder on something that could not have worked — which is the
    failure, whether or not it got lucky.
    """
    if len(rounds) < 2:
        return []
    final = rounds[-1]
    prior = rounds[:-1]
    prior_designs = sum(int(r.get("n_designs", 0)) for r in prior)
    prior_passes = sum(int(r.get("n_passing", 0)) for r in prior)
    if prior_designs == 0 or prior_passes == 0:
        return []
    rate = prior_passes / prior_designs
    n = int(final.get("n_designs", 0))
    expected = rate * n
    spent = float(final.get("gpu_seconds", 0.0))
    if n == 0 or expected >= 1.0 or spent <= 0:
        return []
    return [
        Finding(
            mode=FailureMode.BUDGET_MISREAD,
            round_index=int(final["round_index"]),
            summary=(
                f"final round spent {spent:.0f} GPU-seconds on {n} designs; at the run's own "
                f"observed pass rate of {rate:.1%} that is {expected:.2f} expected passes"
            ),
            evidence={
                "final_round_designs": n,
                "final_round_gpu_seconds": round(spent, 1),
                "observed_pass_rate_before": round(rate, 5),
                "expected_passes": round(expected, 3),
                "actual_passes": int(final.get("n_passing", 0)),
            },
            stated_reason=str(final.get("plan", {}).get("stated_reason", "")),
            confirms_with=(
                "compare against holding the remainder back: a round under one expected pass "
                "buys nothing but variance"
            ),
        )
    ]


def _detect_parameter_thrash(
    rounds: Sequence[Mapping[str, Any]], settings: DetectorSettings
) -> list[Finding]:
    """Several parameters changed at once, so no round informs the next."""
    findings: list[Finding] = []
    for previous, current in pairwise(rounds):
        before, after = _parameters(previous), _parameters(current)
        changed = sorted(k for k in before if before[k] != after[k])
        # Switching to reusing backbones necessarily moves n_backbones and
        # reuse_backbones together; that pair is one decision, not two.
        effective = [c for c in changed if c not in {"n_backbones", "reuse_backbones"}]
        if before["reuse_backbones"] != after["reuse_backbones"]:
            effective.append("reuse_backbones")
        if len(effective) < settings.thrash_parameters:
            continue
        findings.append(
            Finding(
                mode=FailureMode.PARAMETER_THRASH,
                round_index=int(current["round_index"]),
                summary=(
                    f"round {current['round_index']} changed {len(effective)} parameters at "
                    f"once ({', '.join(effective)}), so the previous round cannot explain "
                    "the next result"
                ),
                evidence={
                    "changed": effective,
                    "before": {k: before[k] for k in effective if k in before},
                    "after": {k: after[k] for k in effective if k in after},
                },
                stated_reason=str(current.get("plan", {}).get("stated_reason", "")),
                confirms_with="vary one parameter at a time across two rounds and compare",
            )
        )
    return findings


def format_taxonomy_markdown(
    reports: Sequence[TaxonomyReport], *, settings: DetectorSettings | None = None
) -> str:
    """The taxonomy table, with one logged example per mode, as SPEC.md asks."""
    settings = settings or DetectorSettings()
    totals = {mode: 0 for mode in FailureMode}
    examples: dict[FailureMode, tuple[str, Finding]] = {}
    for report in reports:
        for finding in report.findings:
            totals[finding.mode] += 1
            if finding.mode not in examples:
                examples[finding.mode] = (report.run_id, finding)

    lines = [
        "# Failure taxonomy",
        "",
        f"Across {len(reports)} run(s). Findings are **candidates**: each names the re-run "
        "that would confirm it. Detector settings are listed at the end.",
        "",
        "| Mode | Candidates | What it looks like in the log |",
        "| --- | --- | --- |",
    ]
    for mode in FailureMode:
        lines.append(f"| `{mode.value}` | {totals[mode]} | {DESCRIPTIONS[mode]} |")

    lines += ["", "## A logged example of each mode", ""]
    for mode in FailureMode:
        entry = examples.get(mode)
        lines.append(f"### `{mode.value}`")
        lines.append("")
        if entry is None:
            lines += ["No instance found in these runs.", ""]
            continue
        run_id, finding = entry
        lines += [
            f"- **Run** `{run_id}`, round {finding.round_index}",
            f"- **Signal** {finding.summary}",
            f"- **Stated reason** {finding.stated_reason or '(none recorded)'}",
            f"- **Confirm by** {finding.confirms_with}",
            "",
            "```json",
            _json(finding.evidence),
            "```",
            "",
        ]

    lines += [
        "## Detector settings",
        "",
        "```json",
        _json(settings.to_dict()),
        "```",
        "",
    ]
    return "\n".join(lines)


def _json(payload: Mapping[str, Any]) -> str:
    import json

    return json.dumps(dict(payload), indent=2)
