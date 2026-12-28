"""Paired 518/770 DINOv2 sensitivity check on fixed masks and references."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from spatial import describe, register, match, encoder

SIZES = (518, 770)


def evaluate(query, reference, matrix, size):
    mask, tokens, xy, canvas = query
    scale = size / SIZES[0]
    # Keep registration and search radius identical in normalized coordinates.
    d = match(tokens, reference[1], xy / scale, reference[2] / scale, matrix, 56)
    keep = np.isfinite(d)
    if not keep.any():
        return None, None, 0., canvas, None
    point = xy[np.nanargmax(d)]
    score = np.sort(d[keep])[-int(np.ceil(keep.sum()*.01)):].mean()
    grid = np.zeros((size//14, size//14), np.float32)
    grid[xy[keep,1]//14, xy[keep,0]//14] = d[keep]
    alpha = np.clip((cv2.resize(grid,(size,size))-.10)/.45,0,1)*200*mask
    out = canvas.copy()
    out.paste((255,40,0),(0,0,size,size),Image.fromarray(alpha.astype('uint8')))
    x,y = point
    radius = round(10*scale)
    ImageDraw.Draw(out).ellipse((x-radius,y-radius,x+radius,y+radius),
                                outline='yellow',width=round(2*scale))
    top = keep & (d >= np.quantile(d[keep],.95))
    region = np.zeros(grid.shape, np.uint8)
    region[xy[top,1]//14,xy[top,0]//14] = 1
    region = cv2.resize(region,(518,518),interpolation=cv2.INTER_NEAREST).astype(bool)
    return float(score), point / size, float(keep.mean()), out, region


def dice(a,b):
    if a is None or b is None:
        return None
    return 2*np.count_nonzero(a & b)/max(1,np.count_nonzero(a)+np.count_nonzero(b))


def run(images, masks, pairs, output, extract):
    output.mkdir(parents=True, exist_ok=False)
    refs, results = {}, []
    with pairs.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r['image'] for r in rows}) != len(rows):
        raise ValueError('Supply one row per query')
    if {r['image'] for r in rows} & {r['reference'] for r in rows}:
        raise ValueError('Query and reference files must be disjoint')
    for i,row in enumerate(rows):
        name, ref = row['image'], row['reference']
        peaks, regions = [], []
        panel = Image.new('RGB',(1554,518),'white')
        record = dict(image=name,reference=ref,panel=f'{i:03}.jpg')
        for j,size in enumerate(SIZES):
            if (ref,size) not in refs:
                refs[ref,size] = describe(images,masks,ref,extract,size)
            reference = refs[ref,size]
            query = describe(images,masks,name,extract,size)
            if j == 0:
                matrix,_,iou = register(query[0],reference[0])
                record['iou'] = round(iou,5)
                panel.paste(query[3])
                aligned = iou >= .75
            score,peak,coverage,heat,region = evaluate(query,reference,matrix,size)
            regions.append(region)
            panel.paste(heat.resize((518,518)),((j+1)*518,0))
            record[f'score_{size}'] = None if score is None else round(score,5)
            record[f'coverage_{size}'] = round(coverage,5)
            aligned &= coverage >= .90
            if peak is not None:
                peaks.append(peak)
                record[f'x_{size}'],record[f'y_{size}'] = np.round(peak,5)
            else:
                record[f'x_{size}']=record[f'y_{size}']=None
        shift = np.linalg.norm(peaks[0]-peaks[1]) if len(peaks)==2 else None
        record['top5_dice'] = dice(*regions)
        record['shift_fraction'] = None if shift is None else round(float(shift),5)
        record['status'] = ('check_pair' if not aligned else
                            'near' if shift <= .10 else 'moved')
        panel.save(output/record['panel'],quality=93)
        results.append(record)
    with (output/'scores.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('images','masks','pairs','output'):
        p.add_argument(k,type=Path)
    p.add_argument('--model',default='facebook/dinov2-small')
    p.add_argument('--offline',action='store_true')
    a=p.parse_args()
    run(a.images,a.masks,a.pairs,a.output,encoder(a.model,a.offline))
