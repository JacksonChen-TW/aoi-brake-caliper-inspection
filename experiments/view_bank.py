"""V4.13: rank an independent OK bank for view review, never overwrite pairs."""
import argparse
import csv
from pathlib import Path

import numpy as np
from spatial import describe, encoder, register


def similarity(query, ref, matrix, size):
    # Symmetric local nearest neighbours, unmatched patches contribute zero.
    _, a, x, _ = query
    _, b, y, _ = ref
    x = (x * (518 / size)) @ matrix[:, :2].T + matrix[:, 2]
    y = y * (518 / size)
    dist2 = (x*x).sum(1)[:, None] + (y*y).sum(1) - 2*(x@y.T)
    near = dist2 <= 56**2
    scores = np.where(near, np.maximum(a @ b.T, 0), 0)
    return float((scores.max(0).mean() + scores.max(1).mean()) / 2)


def decide(candidates, original, hold):
    ranked = sorted(candidates, key=lambda c: (-c['score'], c['reference']))
    best = ranked[0]
    gap = best['score'] - ranked[1]['score']
    leaders = [max(ranked, key=lambda c: c[k])['reference']
               for k in ('sim518','sim770')]
    if best['iou'] < .75 or gap < .03 or leaders != [best['reference']]*2:
        status = 'uncertain'
    elif original != best['reference']:
        status = 'review_change'
    else:
        status = 'review_prior' if hold else 'retain'
    return ranked, gap, status


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def run(images, masks, pairs, bank, output, extract):
    rows = read(pairs)
    refs = [r['reference'] for r in read(bank)]
    names = [r['image'] for r in rows]
    if len(set(refs)) < 2 or len(set(refs)) != len(refs):
        raise ValueError('Require at least two distinct references')
    if not names or len(set(names)) != len(names) or set(names).intersection(refs):
        raise ValueError('Require unique queries separate from bank')
    if any(r['reference'] not in refs or r['hold'] not in ('0','1') for r in rows):
        raise ValueError('Check original references and hold flags')
    sizes = (518,770)
    pool = {(n,s): describe(images,masks,n,extract,s) for n in refs for s in sizes}
    records = []
    for row in rows:
        q = {s: describe(images,masks,row['image'],extract,s) for s in sizes}
        candidates = []
        for n in refs:
            matrix, _, iou = register(q[518][0],pool[n,518][0])
            a,b = [similarity(q[s],pool[n,s],matrix,s) for s in sizes]
            candidates.append(dict(reference=n, iou=iou, sim518=a, sim770=b,
                                   score=.5*iou+.25*(a+b)))
        ranked, gap, status = decide(candidates,row['reference'],row['hold']=='1')
        for rank,c in enumerate(ranked,1):
            records.append(dict(image=row['image'], original=row['reference'],
                                hold=row['hold'], rank=rank, **c, margin=gap, status=status))
    with output.open('x',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('images','masks','pairs','bank','output'):
        p.add_argument(key,type=Path)
    p.add_argument('--model',default='facebook/dinov2-small')
    p.add_argument('--offline',action='store_true')
    args = p.parse_args()
    run(args.images,args.masks,args.pairs,args.bank,args.output,encoder(args.model,args.offline))
