"""Offline V4 exposure audit for registered RGB triplets."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

LIGHTS = ('diffuse', 'left', 'right')


def load(path, mode):
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert(mode))


def process(folder, output):
    paths = [folder / (name + '.png') for name in LIGHTS]
    missing = [p.stem for p in paths if not p.is_file()]
    if missing:
        raise ValueError('missing ' + ','.join(missing))
    frames = [load(p, 'RGB') for p in paths]
    if len({f.shape for f in frames}) != 1:
        raise ValueError('different image sizes')
    h, w = frames[0].shape[:2]
    roi_path = folder / 'roi.png'
    roi = load(roi_path, 'L') > 127 if roi_path.exists() else np.ones((h,w), bool)
    if roi.shape != (h,w) or not roi.any():
        raise ValueError('empty or mismatched ROI')
    fused = np.empty_like(frames[0])
    uncovered = np.zeros_like(roi)
    counts = np.zeros(3, dtype=np.int64)
    # Match inspection.fuse_pixel; limit floating-point buffers on phone images.
    for start in range(0, h, 128):
        sl = slice(start, start + 128)
        rgb = np.stack([f[sl] for f in frames]).astype(np.float32)
        mean = rgb.mean(-1)
        valid = (mean > 8) & (rgb.max(-1) < 250)
        counts += (~valid & roi[sl]).sum(axis=(1,2))
        weights = valid / (1 + ((mean - 125) / 85)**2)
        bad = ~valid.any(0)
        uncovered[sl] = bad & roi[sl]
        weights[0, bad] = 1
        blended = (weights[...,None] * rgb).sum(0) / weights.sum(0)[...,None]
        fused[sl] = np.rint(blended).clip(0,255).astype(np.uint8)
    output.mkdir(parents=True, exist_ok=False)
    Image.fromarray(fused).save(output/'fused.png')
    Image.fromarray(uncovered.astype('uint8') * 255).save(output/'review.png')
    remaining = int(uncovered.sum())
    return dict(status='check_exposure' if remaining else 'check_alignment',
                scope='roi' if roi_path.exists() else 'full', pixels=int(roi.sum()),
                diffuse_bad=int(counts[0]), left_bad=int(counts[1]), right_bad=int(counts[2]),
                recovered=int(counts[0])-remaining, unresolved=remaining)


def batch(root, output, views):
    parts = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith('.'))
    if not parts or not views or len(set(views)) != len(views):
        raise ValueError('need part folders and unique view names')
    if any(v in ('', '.', '..') or Path(v).name != v for v in views):
        raise ValueError('views must be single folder names')
    if root.resolve() in output.resolve().parents:
        raise ValueError('keep reports outside input tree')
    output.mkdir(parents=True, exist_ok=False)
    fields = 'part_id view status scope pixels diffuse_bad left_bad right_bad recovered unresolved reason'
    with (output/'lighting.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields.split())
        writer.writeheader()
        for part in parts:
            for view in views:
                try:
                    info = process(part/view, output/part.name/view)
                except (ValueError, OSError) as exc:
                    info = dict(status='check_input', reason=str(exc))
                writer.writerow(dict(part_id=part.name, view=view, **info))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--views', nargs='+', required=True)
    args = parser.parse_args()
    batch(args.root, args.output, args.views)
