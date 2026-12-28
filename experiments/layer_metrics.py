"""Paired peak stability and synthetic probe response in within-map percentiles."""
from pathlib import Path
import argparse
import csv
import numpy as np
from layer_compare import METHODS,load


def point(h):
    return np.array(np.unravel_index(h.argmax(),h.shape))


def percentile(h,keep,x,y):
    roi = np.s_[y-7:y+8,x-14:x+15]
    local = h[roi][keep[roi]]
    if not len(local):
        raise ValueError('Probe outside comparison support')
    v = local.mean()
    scores = h[keep]
    return 100*((scores<v).mean()+.5*(scores==v).mean())


def run(original,modified,manifest,out):
    with manifest.open() as f:
        rows = list(csv.DictReader(f))
    with out.open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow('image hold method shift light_pct line_pct gain'.split())
        for row in rows:
            if row['kind']!='light':
                continue
            n = row['parent']
            raw = load(original/(n+'.npz'))
            a,b = [load(modified/(k+'_'+n+'.npz')) for k in ('light','line')]
            if not np.array_equal(a['keep'],b['keep']):
                raise ValueError('Probe geometry changed')
            for m in METHODS:
                shift = np.linalg.norm(point(raw[m])-point(a[m]))/518
                v,u = [percentile(z[m],z['keep'],int(row['x']),int(row['y'])) for z in (a,b)]
                w.writerow([n,row['hold'],m,shift,v,u,u-v])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('original','modified','manifest','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.original,a.modified,a.manifest,a.out)
