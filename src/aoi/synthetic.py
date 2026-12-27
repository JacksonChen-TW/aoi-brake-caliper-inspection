"""Synthetic brake-caliper-like images and classifier scores for the demo.

The production dataset and YOLO11s-cls weights are under industry NDA, so
the demo generates deterministic stand-ins with the same shapes: a metal
ring (caliper body) on a dark background, optionally with a bright defect
blob, plus score samples matching the V2 operating point.
"""
from __future__ import annotations

import math
import random


def synthetic_caliper(size=64, defect=False, seed=0):
    rng = random.Random(seed)
    img = []
    cx = cy = size / 2
    for y in range(size):
        row = []
        for x in range(size):
            d = math.hypot(x - cx, y - cy)
            if 12 <= d <= 26:  # caliper ring
                base = 150 + int(40 * math.sin(x / 5.0)) + rng.randint(-8, 8)
                px = (base, base - 10, base - 25)
            else:
                px = (25, 25, 25)
            if defect and math.hypot(x - (cx + 18), y - cy) < 5:
                px = (240, 220, 60)  # bright defect / contamination blob
            row.append(px)
        img.append(row)
    return img


def synthetic_scores(n_ok=100, n_ng=40, seed=1):
    """(p_ng, is_ng) samples at the V2 operating point, tau = 0.5.

    NG scores all sit above tau (escape 0); only ~20% of OK scores are
    confident enough to auto-pass, the rest fall into the review band.
    """
    rng = random.Random(seed)
    samples = []
    for _ in range(n_ng):
        samples.append((rng.uniform(0.55, 0.99), True))
    for i in range(n_ok):
        if i % 5 == 0:  # 20% confident OK
            samples.append((rng.uniform(0.01, 0.09), False))
        else:
            samples.append((rng.uniform(0.12, 0.45), False))
    rng.shuffle(samples)
    return samples
