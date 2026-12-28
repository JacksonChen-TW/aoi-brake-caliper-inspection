"""V4.12 offline review. Supply images, masks, pairs CSV and new output directory.
Pairs require image,reference and optional hold=1 for unresolved prior matches.
Reference pool = distinct references in CSV. Only suggest alternatives.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from spatial import describe, encoder, match, register

SIDE = 518


def field(query, reference, matrix):
    mask, tokens, xy, _ = query
    size = len(mask)
    scale = SIDE / size
    d = match(tokens, reference[1], xy * scale, reference[2] * scale, matrix, 56)
    valid = np.isfinite(d)
    grid = np.zeros((size // 14, size // 14), np.float32)
    y, x = xy[valid, ::-1].T // 14
    grid[y, x] = d[valid]
    support = np.zeros_like(grid)
    support[y, x] = 1
    weight = cv2.resize(support, (SIDE, SIDE))
    heat = cv2.resize(grid, (SIDE, SIDE)) / np.maximum(weight, 1e-6)
    return heat, weight >= .5, valid.mean()


def risks(mask, canvas):
    # Approximate half-patch border and local fraction of near-white pixels.
    border = cv2.distanceTransform(np.pad(mask.astype('uint8'), 1), cv2.DIST_L2, 5)[1:-1,1:-1] <= 7
    bright = (np.asarray(canvas).min(axis=2) >= 240) & mask
    glare = cv2.blur(bright.astype('float32'), (15, 15)) >= .05
    return border, glare


def fuse(a, b, valid, border, glare):
    raw = np.where(valid, np.sqrt(a * b), 0.)
    return raw, raw * np.where(border, .8, 1.) * np.where(glare, .7, 1.)


def peak(heat):
    if heat.max() <= 0:
        return None
    return tuple(map(int, np.unravel_index(heat.argmax(), heat.shape)))


def overlay(canvas, heat, point):
    out = canvas.copy()
    alpha = np.clip((heat - .1) / .45, 0, 1) * 200
    out.paste((255, 40, 0), (0, 0, SIDE, SIDE), Image.fromarray(alpha.astype('uint8')))
    if point is not None:
        y, x = point
        ImageDraw.Draw(out).ellipse((x-10,y-10,x+10,y+10),outline='yellow',width=2)
    return out


def run(images, masks, pairs, output, extract):
    with pairs.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    names = {r['image'] for r in rows}
    pool = sorted({r['reference'] for r in rows})
    if not rows or len(names) != len(rows) or names.intersection(pool):
        raise ValueError('Require unique queries disjoint from references')
    output.mkdir(parents=True, exist_ok=False)
    sizes = (SIDE, 770)
    refs = {(n,s): describe(images,masks,n,extract,s) for n in pool for s in sizes}
    results = []
    for i, row in enumerate(rows):
        name, ref = row['image'], row['reference']
        queries = [describe(images,masks,name,extract,s) for s in sizes]
        mask, _, _, canvas = queries[0]
        fits = {n: register(mask, refs[n,SIDE][0]) for n in pool}
        ranked = sorted(pool, key=lambda n: -fits[n][2])
        best = ranked[0]
        matrix, _, iou = fits[ref]
        maps = [field(q, refs[ref,s], matrix) for q,s in zip(queries,sizes)]
        valid = mask & maps[0][1] & maps[1][1]
        border, glare = risks(mask, canvas)
        raw, adjusted = fuse(maps[0][0], maps[1][0], valid, border, glare)
        p, q = peak(raw), peak(adjusted)
        coverage = min(m[2] for m in maps)
        gap = fits[best][2]-fits[ranked[1]][2] if len(pool)>1 else None
        hold = (row.get('hold','0') != '0' or iou < .75 or coverage < .9 or
                best != ref or (gap is not None and gap < .03) or q is None)
        record = dict(image=name, reference=ref, best=best, iou=iou,
                      best_iou=fits[best][2], margin=gap, coverage=coverage,
                      check_pair=int(hold), panel=f'{i:03}.jpg')
        panel = Image.new('RGB',(3*SIDE,SIDE))
        panel.paste(canvas)
        for j,(label,heat,point) in enumerate([('raw',raw,p),('adjusted',adjusted,q)],1):
            panel.paste(overlay(canvas,heat,point),(j*SIDE,0))
            record[label+'_x'] = point[1] if point else None
            record[label+'_y'] = point[0] if point else None
            record[label+'_border'] = int(border[point]) if point else None
            record[label+'_bright'] = int(glare[point]) if point else None
        record['shift'] = float(np.linalg.norm(np.subtract(p,q))/SIDE) if p and q else None
        panel.save(output/record['panel'],quality=93)
        results.append(record)
    with (output/'fusion.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('images','masks','pairs','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--model',default='facebook/dinov2-small')
    parser.add_argument('--offline',action='store_true')
    args = parser.parse_args()
    run(args.images,args.masks,args.pairs,args.output,encoder(args.model,args.offline))
