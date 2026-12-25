"""Round-planning policies.

A policy sees only what the MCP tool surface would give an agent: round
summaries, score distributions, the filter breakdown, and the budget. It never
sees coordinates, and it never sees the simulator's latent variables — a policy
that could read backbone potential directly would make the whole experiment
circular.

The adaptive policy here is written to be *capable* of the failure modes in
SPEC.md, not guarded against them. Removing its ability to abandon a family
early or to chase pLDDT would make the taxonomy empty, and the taxonomy is the
primary artifact.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import numpy as np

from ..config import RunConfig
from ..filters import INTERFACE_PAE, PLDDT, SELF_CONSISTENCY, ThresholdSet
from ..types import RoundPlan, RoundSummary


@dataclass
class PolicyState:
    """Everything a policy is allowed to read."""

    round_index: int
    rounds: Sequence[RoundSummary]
    budget_total_s: float
    budget_remaining_s: float
    config: RunConfig
    thresholds: ThresholdSet
    filter_breakdown: Mapping[str, int] = field(default_factory=dict)
    """``sole_failure_counts`` from the most recent round's filter report."""

    @property
    def last(self) -> RoundSummary | None:
        return self.rounds[-1] if self.rounds else None

    @property
    def spent_fraction(self) -> float:
        if self.budget_total_s <= 0:
            return 1.0
        return 1.0 - self.budget_remaining_s / self.budget_total_s

    def best_backbones(self, limit: int) -> list[tuple[str, float]]:
        """Backbones seen so far, best (lowest) interface pAE first."""
        best: dict[str, float] = {}
        for summary in self.rounds:
            for backbone_id, value in summary.best_by_backbone.items():
                if backbone_id not in best or value < best[backbone_id]:
                    best[backbone_id] = value
        return sorted(best.items(), key=lambda kv: kv[1])[:limit]

    def total_passing(self) -> int:
        return sum(r.n_passing for r in self.rounds)


class Policy(Protocol):
    name: str

    def next_plan(self, state: PolicyState) -> RoundPlan | None:
        """The next round's parameters, or ``None`` to stop."""
        ...


def _default_plan(config: RunConfig, hotspots: Sequence[str] | None = None) -> RoundPlan:
    defaults = config.round_defaults
    return RoundPlan(
        n_backbones=defaults.n_backbones,
        seqs_per_backbone=defaults.seqs_per_backbone,
        length_range=defaults.length_range,
        temperature=defaults.temperature,
        hotspots=tuple(hotspots if hotspots is not None else config.target.hotspots),
        score_affinity=defaults.score_affinity,
    )


# ---------------------------------------------------------------------------
# Arm 1: the fixed pipeline
# ---------------------------------------------------------------------------


@dataclass
class FixedPolicy:
    """The baseline: identical parameters every round, no feedback.

    It does not read ``state`` beyond the budget, which is the point — this is
    the protocol that generates blindly and filters once at the end.
    """

    config: RunConfig
    name: str = "fixed"

    def next_plan(self, state: PolicyState) -> RoundPlan | None:
        if state.round_index >= self.config.agent.max_rounds:
            return None
        return _default_plan(self.config).with_reason(
            "fixed protocol: unchanged parameters, no feedback from scores"
        )


# ---------------------------------------------------------------------------
# Arm 3: random reallocation
# ---------------------------------------------------------------------------

#: The settings an adaptive policy may choose between. The random arm draws
#: from exactly this space so that any difference between the two arms is the
#: adaptation, not a wider or narrower menu.
PARAMETER_GRID: dict[str, tuple[Any, ...]] = {
    "n_backbones": (2, 4, 8, 16),
    "seqs_per_backbone": (4, 8, 16, 32),
    "temperature": (0.05, 0.1, 0.2, 0.3),
    "length_span": ("short", "mid", "full"),
}


def _length_range(config: RunConfig, span: str) -> tuple[int, int]:
    low, high = config.round_defaults.length_range
    mid = (low + high) // 2
    return {
        "short": (low, max(low + 5, mid - 5)),
        "mid": (max(low, mid - 10), min(high, mid + 10)),
        "full": (low, high),
    }[span]


@dataclass
class RandomReallocationPolicy:
    """Spends the same budget on randomly chosen settings, ignoring the scores.

    This is the control for variance. If the agent's gain does not survive
    comparison with this arm, the gain was in the parameter settings the agent
    happened to pick, not in its reading of the scores.
    """

    config: RunConfig
    seed: int
    name: str = "random"

    def next_plan(self, state: PolicyState) -> RoundPlan | None:
        if state.round_index >= self.config.agent.max_rounds:
            return None
        rng = _rng(self.seed, "random-arm", state.round_index)
        span = str(PARAMETER_GRID["length_span"][int(rng.integers(3))])
        hotspot_pool = hotspot_candidates(self.config.target.hotspots)
        hotspots = hotspot_pool[int(rng.integers(len(hotspot_pool)))]
        return RoundPlan(
            n_backbones=int(PARAMETER_GRID["n_backbones"][int(rng.integers(4))]),
            seqs_per_backbone=int(PARAMETER_GRID["seqs_per_backbone"][int(rng.integers(4))]),
            length_range=_length_range(self.config, span),
            temperature=float(PARAMETER_GRID["temperature"][int(rng.integers(4))]),
            hotspots=hotspots,
            score_affinity=self.config.round_defaults.score_affinity,
        ).with_reason(
            "random reallocation: settings drawn without reading any score",
            draw="uniform over the shared parameter grid",
        )


# ---------------------------------------------------------------------------
# Arm 2: the agent
# ---------------------------------------------------------------------------


@dataclass
class HeuristicAgentPolicy:
    """A deterministic adaptive policy: the reproducible stand-in for the agent.

    The treatment arm in the write-up is Claude driving the MCP server, but an
    LLM in the loop is not reproducible across nine runs and cannot be run in
    CI. This policy implements the same reading of the same numbers as explicit
    rules, so the matrix can be re-run exactly and the two can be compared
    against each other as well as against the baseline.

    Its rules, in priority order:

    1. **Exploit a promising backbone.** Any backbone within ``exploit_margin``
       of the interface pAE threshold gets more sequences. This is the move the
       hypothesis says wins on pass rate and loses on diversity.
    2. **Fix the confidence metrics** when they are the only thing failing:
       lower the temperature and shorten the binder.
    3. **Move the epitope** when several rounds on one hotspot set have
       produced nothing close. This is the move an agent prone to
       ``diagnosis_confusion`` fails to make.
    4. **Widen the search** otherwise.

    Nothing here is tuned against the simulator's latent variables; the rules
    are the ones a person would write from the tool surface alone.
    """

    config: RunConfig
    seed: int
    name: str = "agent-heuristic"
    exploit_margin: float = 4.0
    patience: int = 2
    max_exploit_backbones: int = 3

    def next_plan(self, state: PolicyState) -> RoundPlan | None:
        if state.round_index >= self.config.agent.max_rounds:
            return None
        if not state.rounds:
            return _default_plan(self.config).with_reason(
                "opening sweep at the configured defaults; nothing to adapt to yet",
                budget_remaining_s=round(state.budget_remaining_s, 1),
            )

        last = state.last
        assert last is not None
        threshold = self.thresholds_ipae(state)
        promising = [
            (backbone_id, value)
            for backbone_id, value in state.best_backbones(self.max_exploit_backbones)
            if value < threshold + self.exploit_margin
        ]

        # Rule 1: concentrate on what is already close.
        if promising:
            focus = tuple(backbone_id for backbone_id, _ in promising)
            best_value = promising[0][1]
            seqs = min(self.config.round_defaults.seqs_per_backbone * 4, 64)
            return replace(
                _default_plan(self.config, last.plan.hotspots),
                reuse_backbones=focus,
                seqs_per_backbone=seqs,
                temperature=max(0.05, last.plan.temperature * 0.75),
                n_backbones=0,
            ).with_reason(
                f"raising sampling count on the {len(focus)} backbone(s) under "
                f"ipAE {threshold + self.exploit_margin:.0f}",
                prev_round_pass_rate=round(last.pass_rate, 4),
                best_ipae=best_value,
                focus_backbones=list(focus),
            )

        # Rule 2: the interface is fine but confidence is not.
        sole = state.filter_breakdown
        confidence_only = sole.get(PLDDT, 0) + sole.get(SELF_CONSISTENCY, 0)
        interface_only = sole.get(INTERFACE_PAE, 0)
        if confidence_only > interface_only and confidence_only > 0:
            low, high = last.plan.length_range
            return replace(
                _default_plan(self.config, last.plan.hotspots),
                temperature=max(0.05, last.plan.temperature * 0.5),
                length_range=(low, max(low + 5, (low + high) // 2)),
            ).with_reason(
                "designs are failing only on pLDDT or self-consistency; lowering "
                "temperature and shortening the binder",
                sole_failure_counts=dict(sole),
                best_ipae=last.best_interface_pae,
            )

        # Rule 3: nothing on this surface is close, after some patience.
        stale = self._rounds_on_current_hotspots(state)
        if self.config.agent.allow_hotspot_changes and stale >= self.patience:
            pool = hotspot_candidates(self.config.target.hotspots)
            tried = {r.plan.hotspots for r in state.rounds}
            untried = [h for h in pool if h not in tried]
            if untried:
                rng = _rng(self.seed, "hotspot", state.round_index)
                choice = untried[int(rng.integers(len(untried)))]
                return replace(
                    _default_plan(self.config, choice),
                ).with_reason(
                    f"{stale} rounds on this hotspot set with nothing under ipAE "
                    f"{threshold + self.exploit_margin:.0f}; moving the epitope",
                    rounds_on_hotspots=stale,
                    best_ipae=last.best_interface_pae,
                    hotspots_tried=len(tried),
                )

        # Rule 4: widen.
        return replace(
            _default_plan(self.config, last.plan.hotspots),
            n_backbones=min(self.config.round_defaults.n_backbones * 2, 24),
            seqs_per_backbone=max(self.config.round_defaults.seqs_per_backbone // 2, 2),
        ).with_reason(
            "no backbone close to the interface threshold; widening the backbone search "
            "instead of sampling more sequences on the ones already seen",
            best_ipae=last.best_interface_pae,
            prev_round_pass_rate=round(last.pass_rate, 4),
        )

    def thresholds_ipae(self, state: PolicyState) -> float:
        value = state.thresholds.max_interface_pae
        # With interface pAE disabled there is no interface signal to steer on,
        # so the policy falls back to the published Bennett threshold purely as
        # a steering heuristic. It never changes what counts as a pass.
        return float(value) if value is not None else 10.0

    def _rounds_on_current_hotspots(self, state: PolicyState) -> int:
        if not state.rounds:
            return 0
        current = state.rounds[-1].plan.hotspots
        count = 0
        for summary in reversed(state.rounds):
            if summary.plan.hotspots != current:
                break
            count += 1
        return count


def hotspot_candidates(hotspots: Sequence[str], *, max_sets: int = 6) -> list[tuple[str, ...]]:
    """Candidate hotspot sets derived from the configured one.

    An agent is allowed to move the epitope, but only within the surface the
    config declared: inventing hotspots elsewhere on the target would change
    the task rather than adapt to it. The candidates are contiguous windows of
    the recorded hotspot list, which keeps each set a coherent patch.
    """
    hotspots = tuple(hotspots)
    if len(hotspots) <= 2:
        return [hotspots]
    candidates: list[tuple[str, ...]] = [hotspots]
    window = max(2, len(hotspots) // 2)
    for start in range(0, len(hotspots) - window + 1):
        candidate = hotspots[start : start + window]
        if candidate not in candidates:
            candidates.append(candidate)
        if len(candidates) >= max_sets:
            break
    return candidates


def _rng(seed: int, *parts: Any) -> np.random.Generator:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload + struct.pack("<q", seed)).digest()
    return np.random.default_rng(np.frombuffer(digest[:16], dtype=np.uint32))


def build_policy(arm: str, config: RunConfig, *, seed: int) -> Policy:
    """Construct the policy for an arm name."""
    if arm == "fixed":
        return FixedPolicy(config=config)
    if arm == "random":
        return RandomReallocationPolicy(config=config, seed=seed)
    if arm == "agent":
        if config.agent.policy == "claude":
            from .claude_policy import ClaudePolicy

            return ClaudePolicy(config=config, seed=seed)
        return HeuristicAgentPolicy(config=config, seed=seed)
    raise ValueError(f"unknown arm {arm!r}; expected 'fixed', 'random' or 'agent'")
