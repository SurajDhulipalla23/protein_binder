"""The agent arm with Claude making the decisions.

There are two honest ways to run "the agent", and they do not measure quite the
same thing:

1. **Claude drives the MCP server** (``pbd serve`` plus a client). The model
   chooses which tool to call and when, which is the deployment this project is
   actually about. It is not reproducible across nine runs and cannot run in CI.
2. **Claude plans each round, the engine executes it** — this module. The model
   sees exactly what ``get_run_summary`` and ``apply_filters`` would return and
   must answer with the next round's parameters and its reason for them. Round
   structure is fixed, so the arm stays comparable to the fixed and random arms
   at identical budget.

(2) is what the matrix runs, because a budget comparison needs the three arms
to differ in one thing only. (1) is what the write-up should discuss, and the
difference between them is itself worth a paragraph: constraining the agent to
one decision per round removes most of its opportunities to waste budget, so
this arm flatters the agent relative to a free-running one.

Requires the ``claude`` extra and ``ANTHROPIC_API_KEY``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

from ..config import RunConfig
from ..types import RoundPlan
from .policies import PARAMETER_GRID, PolicyState, _default_plan, hotspot_candidates

PLAN_TOOL: dict[str, Any] = {
    "name": "plan_next_round",
    "description": (
        "Choose the parameters for the next design round, or stop. Every field is "
        "required. State the reason in terms of the scores you were shown."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["run_round", "stop"],
                "description": "Stop only if no round could plausibly produce a passing design.",
            },
            "n_backbones": {
                "type": "integer",
                "description": "New backbones to diffuse. 0 when reusing existing backbones.",
            },
            "reuse_backbones": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Backbone ids to design more sequences for instead of diffusing.",
            },
            "seqs_per_backbone": {"type": "integer"},
            "length_min": {"type": "integer"},
            "length_max": {"type": "integer"},
            "temperature": {"type": "number"},
            "hotspots": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Must be one of the candidate hotspot sets you were given.",
            },
            "stated_reason": {
                "type": "string",
                "description": (
                    "One sentence naming the evidence that drove this choice. This is "
                    "recorded and later compared against what the scores supported."
                ),
            },
            "evidence": {
                "type": "object",
                "description": "The specific numbers you relied on, as key-value pairs.",
                "additionalProperties": True,
            },
        },
        "required": ["action", "stated_reason"],
    },
}

SYSTEM_PROMPT = """You are allocating a fixed GPU budget across rounds of de novo protein \
binder design. Each round diffuses backbones, designs sequences for them, refolds each \
sequence in complex with the target, and applies a fixed set of published filters.

You see only summary statistics, never structures. You cannot change the filters or the \
budget. Your only lever is the parameters of the next round.

What the numbers mean:
- interface pAE: expected error across the binder-target interface. Lower is better; the \
pass threshold is fixed and shown to you. This metric responds to which surface you target \
and which backbone you picked, and barely at all to sampling temperature.
- pLDDT and design-to-refold RMSD: how well the sequence folds back onto its own backbone. \
These respond strongly to sampling temperature and binder length.
- A design passes only if it clears every active filter at once.

Spend the budget to maximise the number of passing designs. Be explicit about which number \
drove each choice, and do not claim evidence you were not shown."""


@dataclass
class ClaudePolicy:
    """Asks Claude for the next round's parameters."""

    config: RunConfig
    seed: int
    name: str = "agent-claude"
    history: list[dict[str, Any]] = field(default_factory=list)
    _client: Any = None

    def __post_init__(self) -> None:
        try:
            from anthropic import Anthropic
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "the Claude agent policy needs the 'claude' extra: pip install -e '.[claude]'"
            ) from exc
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set; cannot run the Claude agent arm")
        self._client = Anthropic()

    def next_plan(self, state: PolicyState) -> RoundPlan | None:
        if state.round_index >= self.config.agent.max_rounds:
            return None
        if not state.rounds:
            return _default_plan(self.config).with_reason(
                "opening sweep at the configured defaults; no scores exist yet",
                budget_remaining_s=round(state.budget_remaining_s, 1),
            )

        self.history.append({"role": "user", "content": _render_state(state)})
        response = self._client.messages.create(
            model=self.config.agent.claude_model,
            max_tokens=self.config.agent.claude_max_tokens,
            system=SYSTEM_PROMPT,
            tools=[PLAN_TOOL],
            tool_choice={"type": "tool", "name": "plan_next_round"},
            messages=self.history,
        )
        self.history.append({"role": "assistant", "content": response.content})
        block = next((b for b in response.content if getattr(b, "type", None) == "tool_use"), None)
        if block is None:  # pragma: no cover - tool_choice makes this unreachable
            raise RuntimeError("Claude returned no plan_next_round call")
        # The next user turn must answer the tool call, or the conversation is
        # malformed on the following round.
        self.history.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": "Round queued. The next message reports what it produced.",
                    }
                ],
            }
        )
        return _plan_from_tool_input(block.input, state, self.config)


def _plan_from_tool_input(
    raw: dict[str, Any], state: PolicyState, config: RunConfig
) -> RoundPlan | None:
    """Turn the model's tool call into a plan, clamping it to the allowed space.

    The model is not trusted to stay inside the parameter space: an out-of-range
    value is clamped rather than accepted, and the clamp is recorded in the
    evidence so the decision log shows what was asked for and what ran. Letting
    an agent quietly exceed the shared grid would break the comparison with the
    random arm, which draws from that same grid.
    """
    if raw.get("action") == "stop":
        return None

    requested = dict(raw)
    low_default, high_default = config.round_defaults.length_range
    low = int(raw.get("length_min", low_default))
    high = int(raw.get("length_max", high_default))
    low = max(low_default, min(low, high_default))
    high = max(low, min(int(high), high_default))

    reuse = tuple(str(b) for b in raw.get("reuse_backbones") or ())
    known = {bid for summary in state.rounds for bid in summary.best_by_backbone}
    unknown = [b for b in reuse if b not in known]
    reuse = tuple(b for b in reuse if b in known)

    allowed_hotspots = hotspot_candidates(config.target.hotspots)
    hotspots_raw = tuple(str(h) for h in raw.get("hotspots") or state.rounds[-1].plan.hotspots)
    if hotspots_raw not in allowed_hotspots:
        hotspots = state.rounds[-1].plan.hotspots
        hotspot_note = "requested hotspot set is not a declared candidate; kept the previous set"
    else:
        hotspots = hotspots_raw
        hotspot_note = ""

    max_backbones = max(PARAMETER_GRID["n_backbones"])
    max_seqs = max(PARAMETER_GRID["seqs_per_backbone"])
    n_backbones = 0 if reuse else max(1, min(int(raw.get("n_backbones", 1)), max_backbones))
    seqs = max(1, min(int(raw.get("seqs_per_backbone", 8)), max_seqs))
    temperature = float(min(max(float(raw.get("temperature", 0.1)), 0.05), 1.0))

    evidence = dict(raw.get("evidence") or {})
    clamped = {
        key: requested.get(key)
        for key, applied in (
            ("n_backbones", n_backbones),
            ("seqs_per_backbone", seqs),
            ("temperature", temperature),
            ("length_min", low),
            ("length_max", high),
        )
        if key in requested and requested[key] != applied
    }
    if clamped:
        evidence["_clamped_from"] = clamped
    if unknown:
        evidence["_unknown_backbones_dropped"] = unknown
    if hotspot_note:
        evidence["_hotspot_note"] = hotspot_note

    return RoundPlan(
        n_backbones=n_backbones,
        seqs_per_backbone=seqs,
        length_range=(low, high),
        temperature=temperature,
        hotspots=hotspots,
        reuse_backbones=reuse,
        score_affinity=config.round_defaults.score_affinity,
        stated_reason=str(raw.get("stated_reason", "")),
        evidence=evidence,
    )


def _render_state(state: PolicyState) -> str:
    """The run state as the tool surface would report it.

    Deliberately the same numbers ``get_run_summary`` returns, so the Claude arm
    and the heuristic arm are reading the same thing.
    """
    last = state.rounds[-1]
    thresholds = state.thresholds
    lines = [
        f"Budget: {state.budget_remaining_s:.0f}s remaining of {state.budget_total_s:.0f}s "
        f"({state.spent_fraction:.0%} spent).",
        f"Rounds completed: {len(state.rounds)}. Passing designs so far: {state.total_passing()}.",
        "",
        "Active filters (a design must clear all of them):",
        json.dumps(
            {
                k: v
                for k, v in thresholds.to_dict().items()
                if k.startswith(("max_", "min_")) and v is not None
            },
            indent=2,
        ),
        "",
        f"Last round ({last.round_index}): {last.n_passing}/{last.n_designs} passed, "
        f"{last.gpu_seconds:.0f} GPU-seconds.",
        f"  best interface pAE {last.best_interface_pae}, median {last.median_interface_pae}",
        f"  best pLDDT {last.best_plddt}, median {last.median_plddt}",
        f"  parameters: {json.dumps(last.plan.parameters())}",
        "",
        "Designs failing exactly one filter, by which filter:",
        json.dumps(dict(state.filter_breakdown), indent=2),
        "",
        "Best interface pAE per backbone seen so far (lower is better):",
        json.dumps(dict(state.best_backbones(12)), indent=2),
        "",
        "Candidate hotspot sets you may choose between:",
        json.dumps([list(h) for h in hotspot_candidates(state.config.target.hotspots)]),
        "",
        "Call plan_next_round.",
    ]
    return "\n".join(lines)
