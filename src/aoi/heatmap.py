"""Patch-feature anomaly heatmap (DINOv2 track).

Each image patch is embedded as a feature vector; the anomaly score of a
patch is its distance to the nearest reference (known-good) patch feature.
Scores are normalised to [0, 1] to form the heatmap shown to operators.
"""
from __future__ import annotations

import math


def patch_features(img, mask=None, patch=8):
    """Mean RGB + luminance std per patch -> list of (x, y, feature)."""
    h = len(img)
    w = len(img[0]) if h else 0
    out = []
    for py in range(0, h - patch + 1, patch):
        for px in range(0, w - patch + 1, patch):
            if mask is not None and not mask[py + patch // 2][px + patch // 2]:
                continue
            vals = [img[y][x] for y in range(py, py + patch)
                    for x in range(px, px + patch)]
            n = len(vals)
            mean = [sum(v[i] for v in vals) / n / 255.0 for i in range(3)]
            lum = [0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2] for v in vals]
            ml = sum(lum) / n
            std = math.sqrt(sum((v - ml) ** 2 for v in lum) / n) / 255.0
            out.append((px, py, mean + [std]))
    return out


def _dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def anomaly_heatmap(img, reference_features, mask=None, patch=8):
    """Returns list of (x, y, score 0-1); hottest patch scores 1."""
    feats = patch_features(img, mask, patch)
    if not feats or not reference_features:
        return []
    raw = [(x, y, min(_dist(f, r) for r in reference_features))
           for x, y, f in feats]
    peak = max(s for _, _, s in raw) or 1.0
    return [(x, y, s / peak) for x, y, s in raw]


def hotspots(heatmap, threshold=0.7):
    return [(x, y, s) for x, y, s in heatmap if s >= threshold]
