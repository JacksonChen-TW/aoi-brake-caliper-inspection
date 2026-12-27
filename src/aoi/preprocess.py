"""Image preprocessing pipeline: segmentation mask, Lab CLAHE, HSV filter.

Images are represented as list[list[tuple[int, int, int]]] (RGB, 0-255)
so the pipeline runs on the Python standard library alone. In production
the mask comes from SAM2; here `foreground_mask` provides the same
interface (a boolean mask) from a background-colour model, which lets the
rest of the pipeline be exercised end to end without model weights.
"""
from __future__ import annotations

import colorsys
import math

Image = list  # list[list[tuple[int, int, int]]]
Mask = list  # list[list[bool]]


def image_size(img):
    h = len(img)
    w = len(img[0]) if h else 0
    return w, h


def foreground_mask(img, tol=40.0):
    """Boolean foreground mask: pixels far from the corner background colour."""
    w, h = image_size(img)
    corners = [img[0][0], img[0][w - 1], img[h - 1][0], img[h - 1][w - 1]]
    bg = tuple(sum(c[i] for c in corners) / 4.0 for i in range(3))
    mask = []
    for row in img:
        out = []
        for px in row:
            d = math.sqrt(sum((px[i] - bg[i]) ** 2 for i in range(3)))
            out.append(d > tol)
        mask.append(out)
    return mask


def apply_mask(img, mask, fill=(0, 0, 0)):
    return [[px if mask[y][x] else fill for x, px in enumerate(row)]
            for y, row in enumerate(img)]


def rgb_to_lab_l(px):
    """Approximate CIE L* lightness (0-100) from an sRGB pixel."""
    def lin(c):
        c = c / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(px[0]), lin(px[1]), lin(px[2]))
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    f = y ** (1 / 3) if y > 0.008856 else 7.787 * y + 16 / 116
    return 116 * f - 16


def clahe_l_channel(img, tiles=4, clip_limit=2.0):
    """CLAHE on the Lab L channel; colour ratios are preserved by scaling.

    Each tile builds a clipped histogram of L, equalises it, and the
    per-pixel gain is bilinearly interpolated between tile mappings.
    """
    w, h = image_size(img)
    lvals = [[rgb_to_lab_l(px) for px in row] for row in img]
    tw = max(1, w // tiles)
    th = max(1, h // tiles)
    nx = (w + tw - 1) // tw
    ny = (h + th - 1) // th
    maps = []
    for ty in range(ny):
        row_maps = []
        for tx in range(nx):
            hist = [0] * 101
            count = 0
            for y in range(ty * th, min(h, (ty + 1) * th)):
                for x in range(tx * tw, min(w, (tx + 1) * tw)):
                    hist[min(100, int(lvals[y][x]))] += 1
                    count += 1
            clip = max(1.0, clip_limit * count / 101.0)
            excess = sum(max(0.0, c - clip) for c in hist)
            hist = [min(c, clip) + excess / 101.0 for c in hist]
            cdf, acc = [], 0.0
            for c in hist:
                acc += c
                cdf.append(acc / count * 100.0 if count else 0.0)
            row_maps.append(cdf)
        maps.append(row_maps)

    def mapped(x, y):
        fx = min(nx - 1.001, max(0.0, (x + 0.5) / tw - 0.5))
        fy = min(ny - 1.001, max(0.0, (y + 0.5) / th - 0.5))
        x0, y0 = int(fx), int(fy)
        x1, y1 = min(nx - 1, x0 + 1), min(ny - 1, y0 + 1)
        dx, dy = fx - x0, fy - y0
        lv = min(100, int(lvals[y][x]))
        top = maps[y0][x0][lv] * (1 - dx) + maps[y0][x1][lv] * dx
        bot = maps[y1][x0][lv] * (1 - dx) + maps[y1][x1][lv] * dx
        return top * (1 - dy) + bot * dy

    out = []
    for y in range(h):
        row = []
        for x in range(w):
            old_l = lvals[y][x]
            gain = (mapped(x, y) / old_l) if old_l > 1e-6 else 1.0
            gain = max(0.25, min(4.0, gain))
            row.append(tuple(max(0, min(255, round(c * gain))) for c in img[y][x]))
        out.append(row)
    return out


def hsv_filter(img, h_range=(0.0, 1.0), s_min=0.05, v_min=0.05):
    """Zero pixels outside the HSV acceptance band (specular/background cut)."""
    out = []
    for row in img:
        orow = []
        for px in row:
            hh, ss, vv = colorsys.rgb_to_hsv(px[0] / 255, px[1] / 255, px[2] / 255)
            keep = h_range[0] <= hh <= h_range[1] and ss >= s_min and vv >= v_min
            orow.append(px if keep else (0, 0, 0))
        out.append(orow)
    return out


def preprocess(img, mask_tol=40.0):
    """Full pipeline: mask -> Lab CLAHE -> HSV filter. Returns (image, mask)."""
    mask = foreground_mask(img, tol=mask_tol)
    img = apply_mask(img, mask)
    img = clahe_l_channel(img)
    img = hsv_filter(img)
    img = apply_mask(img, mask)
    return img, mask


def foreground_ratio(mask):
    total = sum(len(r) for r in mask)
    fg = sum(sum(1 for v in r if v) for r in mask)
    return fg / total if total else 0.0
