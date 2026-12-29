"""Reconstruct held-out metrics and paired source-level comparisons."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def collect(cases,training):
    truth={r['image']:r for r in read(cases/'cases.csv')}
    folds={r['parent']:r['held_out_fold'] for r in read(training/'groups.csv')}
    rows=read(training/'results.csv')
    keys={(n,m) for n in truth for m in ('linear','lora')}
    if len(rows)!=len(keys) or {(r['image'],r['method']) for r in rows}!=keys:
        raise ValueError('Missing or duplicate held-out case')
    for r in rows:
        d=truth[r['image']]
        if d['parent']!=r['parent'] or folds[r['parent']]!=r['fold']:
            raise ValueError('Unexpected held-out group')
        x,y=int(d['x518']),int(d['y518'])
        for tag in ('before','after'):
            pts=[tuple(map(int,p.split(','))) for p in r[tag+'_pts'].split()]
            rank=next((i for i,(u,v) in enumerate(pts,1) if max(abs(u-x),abs(v-y))<=36),0)
            if rank!=int(r[tag+'_rank']) or len(pts)!=int(r[tag+'_count']):
                raise ValueError('Window mismatch')
            r[tag+'_distances']=[math.hypot(u-x,v-y) for u,v in pts]
    return rows


def metrics(rows,k):
    hit=lambda r,tag:0<int(r[tag+'_rank'])<=k
    b=[hit(r,'before') for r in rows]
    a=[hit(r,'after') for r in rows]
    gained=sum(j and not i for i,j in zip(b,a))
    lost=sum(i and not j for i,j in zip(b,a))
    distances=[min(r['after_distances'][:k]) for r in rows if r['after_distances']]
    return dict(n=len(rows),before=sum(b),after=sum(a),gained=gained,lost=lost,
                net=gained-lost,eligible=len(rows)-sum(b),
                gain_rate=gained/(len(rows)-sum(b)) if not all(b) else None,
                distance=median(distances) if distances else None,
                short_lists=sum(int(r['after_count'])<k for r in rows))


def run(cases,training,out):
    rows=collect(cases,training)
    results=[]
    for m in ('linear','lora'):
        batch=[r for r in rows if r['method']==m]
        for key in ('all','kind','zone','strength','radius','fold','parent'):
            for v in (['all'] if key=='all' else sorted({r[key] for r in batch})):
                selected=[r for r in batch if key=='all' or r[key]==v]
                for k in (1,3,6):
                    results.append(dict(method=m,group=key,value=v,k=k,**metrics(selected,k)))
    with out.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cases','training','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.cases,a.training,a.out)
