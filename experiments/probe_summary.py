"""Aggregate V5.9 results with explicit matched denominators, without ML dependencies."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median


def counts(group,k):
    if not group or not 1<=k<=6:
        raise ValueError('Expected rows and a budget from 1 to 6')
    b=[0<int(r['before_rank'])<=k for r in group]
    a=[0<int(r['after_rank'])<=k for r in group]
    n=len(group)
    gained=sum(y and not x for x,y in zip(b,a))
    lost=sum(x and not y for x,y in zip(b,a))
    result=dict(n=n,before=sum(b),after=sum(a),gained=gained,lost=lost,
                eligible=n-sum(b),new_rate=gained/(n-sum(b)) if n>sum(b) else None)
    for side,field in [('before','baseline_centers'),('after','centers')]:
        distances=[]
        for r in group:
            points=[tuple(map(int,s.split(','))) for s in r[field].split()[:k]]
            if points:
                distances.append(min(math.hypot(x-int(r['x518']),y-int(r['y518'])) for x,y in points))
        result[side+'_distance_median']=median(distances) if distances else None
        result[side+'_short']=sum(int(r[side+'_count'])<k for r in group)
    return result


def summarize(rows):
    main=[r for r in rows if r['method']=='L12']
    if not main or len({(r['image'],r['method']) for r in rows})!=len(rows):
        raise ValueError('Expected one row per image and method')
    groups=[('all','L12','all','all',main)]
    for field in ('kind','zone','radius','strength','reference','parent'):
        for value in sorted({r[field] for r in main}):
            groups.append(('all','L12',field,value,[r for r in main if r[field]==value]))
    paired=[r for r in main if r['paired_subset']=='1']
    if paired:
        for m in ('L12','tiles','mix','union'):
            selected=[r for r in rows if r['method']==m and r['paired_subset']=='1']
            if {r['image'] for r in selected}!={r['image'] for r in paired}:
                raise ValueError('Inconsistent matched subset')
            groups.append(('paired',m,'all','all',selected))
    return [dict(scope=s,method=m,field=f,value=v,budget=k,**counts(group,k))
            for s,m,f,v,group in groups for k in range(1,7)]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('metrics',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    with a.metrics.open(encoding='utf-8-sig') as f:
        stats=summarize(list(csv.DictReader(f)))
    with a.output.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
