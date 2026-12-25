"""The three evaluation arms.

All three run the same engine at the same budget against the same target,
hotspots and filters. They differ only in the policy that chooses each round's
parameters:

``fixed``
    The standard protocol. Same parameters every round, filter at the end. The
    baseline the primary metric is normalised against.
``random``
    The same budget shuffled randomly across the same parameter settings the
    agent may choose from, with no access to the scores. It is the control that
    separates "adapting helped" from "these settings happened to be luckier".
``agent``
    Reads each round's scores and adapts. The treatment.
"""

from __future__ import annotations

from .policies import (
    FixedPolicy,
    HeuristicAgentPolicy,
    Policy,
    PolicyState,
    RandomReallocationPolicy,
    build_policy,
)
from .runner import ArmResult, run_arm

__all__ = [
    "ArmResult",
    "FixedPolicy",
    "HeuristicAgentPolicy",
    "Policy",
    "PolicyState",
    "RandomReallocationPolicy",
    "build_policy",
    "run_arm",
]
