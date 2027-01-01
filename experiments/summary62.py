"""Validate coordinates, then compare paired localization outcomes."""
import csv
from collections import Counter
from pathlib import Path
import sys
import numpy as np


def validate(rows):
    baseline = {r['image']:r for r in rows if r['method']=='L12'}
    methods = ('linear','lora','L4','L8','L12','L4_8_12')
    expected = {(m,n) for m in methods for n in baseline}
    if not baseline or len(expected)!=len(rows) or expected!={(r['method'],r['image']) for r in rows}:
        raise ValueError('Incomplete comparison')
    groups = {}
    for r in rows:
        if groups.setdefault(r['parent'],r['fold'])!=r['fold']:
            raise ValueError('Split parent')
        if any(r[k]!=baseline[r['image']][k] for k in ('parent','x518','y518','kind','zone','radius','strength')):
            raise ValueError('Unpaired case')
        for t in ('before','after'):
            pts = [tuple(map(int,p.split(','))) for p in r[t+'_pts'].split()]
            h = next((i for i,(x,y) in enumerate(pts,1)
                      if max(abs(x-int(r['x518'])),abs(y-int(r['y518'])))<=36),0)
            if not len(pts)==int(r[t+'_count'])<=6 or h!=int(r[t+'_rank']):
                raise ValueError('Rank mismatch')
    return methods,baseline


def summary(rows):
    methods,baseline = validate(rows)
    for group in ('all','kind','zone','fold','parent','radius','strength'):
        for value in (['all'] if group=='all' else sorted({r[group] for r in rows})):
            for method in methods:
                subset = [r for r in rows if r['method']==method and (group=='all' or r[group]==value)]
                for k in (1,3,6):
                    def hits(tag):
                        return {r['image'] for r in subset if 0<int(r[tag+'_rank'])<=k}
                    b,a = hits('before'),hits('after')
                    ref = {r['image'] for r in subset if 0<int(baseline[r['image']]['after_rank'])<=k}
                    low = high = ''
                    if group in ('all','kind'):
                        counts = Counter(r['parent'] for r in subset)
                        delta = Counter(baseline[n]['parent'] for n in a-ref)
                        delta.subtract(baseline[n]['parent'] for n in ref-a)
                        keys = sorted(counts)
                        ids = np.random.default_rng(620).integers(len(keys),size=(5000,len(keys)))
                        diff = np.array([delta[p] for p in keys])[ids].sum(1)
                        size = np.array([counts[p] for p in keys])[ids].sum(1)
                        low,high = np.round(np.percentile(100*diff/size,[2.5,97.5]),2)
                    yield dict(group=group,value=value,method=method,k=k,n=len(subset),
                               before=len(b),after=len(a),gained=len(a-b),lost=len(b-a),
                               wins_vs_L12=len(a-ref),losses_vs_L12=len(ref-a),
                               delta_pp_low=low,delta_pp_high=high)


if __name__=='__main__':
    with Path(sys.argv[1]).open(encoding='utf-8-sig') as f:
        records = list(summary(list(csv.DictReader(f))))
    with Path(sys.argv[2]).open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
