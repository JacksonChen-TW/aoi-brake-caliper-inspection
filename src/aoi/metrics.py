"""Inspection metrics: confusion, escape rate, auto-pass rate, AUROC."""
from __future__ import annotations

from .decision import Decision, decide


def confusion(samples, tau=0.5):
    """Binary confusion at threshold tau. Positive class = NG."""
    tp = fp = tn = fn = 0
    for p_ng, is_ng in samples:
        pred_ng = p_ng >= tau
        if pred_ng and is_ng:
            tp += 1
        elif pred_ng and not is_ng:
            fp += 1
        elif not pred_ng and is_ng:
            fn += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def accuracy(samples, tau=0.5):
    c = confusion(samples, tau)
    total = sum(c.values())
    return (c["tp"] + c["tn"]) / total if total else 0.0


def escape_rate(samples, tau=0.5, auto_pass_conf=0.9):
    """Fraction of NG parts that auto-pass (the costly error)."""
    ng = [(p, y) for p, y in samples if y]
    if not ng:
        return 0.0
    escaped = sum(1 for p, _ in ng
                  if decide(p, tau, auto_pass_conf) is Decision.AUTO_PASS)
    return escaped / len(ng)


def auto_pass_rate(samples, tau=0.5, auto_pass_conf=0.9):
    """Fraction of OK parts released without human review."""
    ok = [(p, y) for p, y in samples if not y]
    if not ok:
        return 0.0
    passed = sum(1 for p, _ in ok
                 if decide(p, tau, auto_pass_conf) is Decision.AUTO_PASS)
    return passed / len(ok)


def review_rate(samples, tau=0.5, auto_pass_conf=0.9):
    if not samples:
        return 0.0
    n = sum(1 for p, _ in samples
            if decide(p, tau, auto_pass_conf) is Decision.REVIEW)
    return n / len(samples)


def auroc(samples):
    """Rank-based AUROC for p_ng against the NG label."""
    pos = [p for p, y in samples if y]
    neg = [p for p, y in samples if not y]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))


def latency_stats(times_ms):
    if not times_ms:
        return {"mean": 0.0, "p95": 0.0, "max": 0.0}
    s = sorted(times_ms)
    idx = min(len(s) - 1, int(0.95 * len(s)))
    return {"mean": sum(s) / len(s), "p95": s[idx], "max": s[-1]}
