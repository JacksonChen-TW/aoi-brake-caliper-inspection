"""Confidence-threshold decision policy for OK / NG classification.

The classifier emits p_ng in [0, 1]. With alarm threshold tau:
  p_ng >= tau            -> REJECT (NG)
  p_ng <= 1 - auto_pass  -> AUTO_PASS (confident OK, no human review)
  otherwise              -> REVIEW (sent to an operator)

At tau = 0.5 on the V2 test set this policy gave NG escape 0 while only
20% of OK parts auto-passed: the rest were routed to review rather than
risking a missed defect. That trade-off is the point of the policy.
"""
from __future__ import annotations

from enum import Enum


class Decision(Enum):
    AUTO_PASS = "auto_pass"
    REVIEW = "review"
    REJECT = "reject"


def decide(p_ng, tau=0.5, auto_pass_conf=0.9):
    if not 0.0 <= p_ng <= 1.0:
        raise ValueError("p_ng must be in [0, 1]")
    if p_ng >= tau:
        return Decision.REJECT
    if (1.0 - p_ng) >= auto_pass_conf:
        return Decision.AUTO_PASS
    return Decision.REVIEW


def sweep_tau(samples, taus=(0.3, 0.4, 0.5, 0.6, 0.7)):
    """samples: list of (p_ng, is_ng). Returns per-tau escape / auto-pass."""
    from .metrics import escape_rate, auto_pass_rate
    return {tau: {"escape": escape_rate(samples, tau),
                  "auto_pass": auto_pass_rate(samples, tau)} for tau in taus}
