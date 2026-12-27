"""Offline multi-view inspection. No hardware or model dependencies."""
from math import isfinite
from .decision import Decision, decide


def starts(n, size=640):
    if n < 1 or size < 1:
        raise ValueError("positive dimensions required")
    last = max(0, n - size)
    return sorted(set(range(0, last, max(1, size * 3 // 4))) | {last})


def inspect_part(rows, views, limits=None):
    """Require one usable observation per view. Auxiliary alarms trigger review."""
    limits = limits or {}
    if not views or len(set(views)) != len(views) or not all(views):
        raise ValueError("specify unique required views")
    if not all(isfinite(t) for t in limits.values()):
        raise ValueError("invalid anomaly threshold")
    review = sorted(r['view'] for r in rows) != sorted(views)
    for row in rows:
        if row.get('usable') != '1':
            review = True
            continue
        try:
            decision = decide(float(row['p_ng']))
            if decision == Decision.REJECT:
                return decision
            review |= decision == Decision.REVIEW
            for key, threshold in limits.items():
                score = float(row[key])
                review |= not isfinite(score) or score >= threshold
        except (KeyError, ValueError, TypeError):
            review = True
    return Decision.REVIEW if review else Decision.AUTO_PASS


def fuse_pixel(pixels):
    """Diffuse, left, right RGB. None means no usable exposure."""
    valid = [p for p in pixels if max(p) < 250 and sum(p) > 24]
    if not valid:
        return None
    weights = [1 / (1 + ((sum(p) / 3 - 125) / 85) ** 2) for p in valid]
    return tuple(round(sum(v*w for v, w in zip(ch, weights))/sum(weights))
                 for ch in zip(*valid))
