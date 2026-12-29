"""V5.9 matched synthetic inspection: paired hits, distance, and off-target churn."""
import argparse
import csv
from pathlib import Path
import numpy as np
from candidate_union import ranked,hit_rank,read
from random_tiles import subset
from synthetic_metrics import projected,changed_percentile,windows
from tile_compare import maps
from dual_branch import normalize


def nearest(pts,x,y):
    return min((float(np.hypot(u-x,v-y)) for u,v,_,_ in pts),default=None)


def off_target(pts,orig,x,y):
    # Centers outside the target box and >36 px from every baseline center.
    # This is a change diagnostic, not an inferred false-positive count.
    return sum(max(abs(u-x),abs(v-y))>36 and
               all(max(abs(u-a),abs(v-b))>36 for a,b,_,_ in orig)
               for u,v,_,_ in pts)


def summarize(before,after,x,y):
    a,b=hit_rank(before,x,y),hit_rank(after,x,y)
    return dict(before_rank=a,after_rank=b,before_count=len(before),after_count=len(after),
                before_distance=nearest(before,x,y),after_distance=nearest(after,x,y),
                added_off_target=off_target(after,before,x,y))


def fields(original,tiles,n,extra):
    with np.load(original/(n+'.npz'),allow_pickle=False) as z:
        a,m=z['L12'],z['keep']
    result={'L12':(a,m)}
    if extra:
        with np.load(tiles/(n+'.npz'),allow_pickle=False) as z:
            b,s=z['heat'],z['keep']
        common=m&s
        result.update(tiles=(b,s),mix=(.5*(normalize(a,common)+normalize(b,common)),common))
    return result


def run(cases,whole,tiled,output,original=Path('res5'),baseline_tiles=Path('tiled')):
    rows=read(cases/'cases.csv')
    extra={r['image'] for r in subset(rows)} if tiled else set()
    if not rows or len({r['image'] for r in rows})!=len(rows):
        raise ValueError('Invalid cases')
    base_name=None
    with output.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=None
        for r in rows:
            n,parent=r['image'],r['parent']
            if parent!=base_name:
                base_name=parent
                base=maps(original,baseline_tiles,parent)
                first=windows(base)
            second=fields(whole,tiled,n,n in extra)
            last=windows(second) if n in extra else {'L12':ranked(*second['L12'],'L12')}
            x,y=int(r['x518']),int(r['y518'])
            target=projected(cases/'targets'/n)
            for method,pts in last.items():
                v=summarize(first[method],pts,x,y)
                a=b=gain=None
                if method!='union':
                    if not np.array_equal(base[method][1],second[method][1]):
                        raise ValueError('Changed support for '+n)
                    a,b=[changed_percentile(*g[method],target) for g in (base,second)]
                    if a is not None and b is not None:
                        gain=b-a
                record=dict(**r,method=method,paired_subset=int(n in extra),**v,
                            before_pct=a,after_pct=b,gain=gain,
                            centers=' '.join(f'{u},{v}' for u,v,_,_ in pts),
                            baseline_centers=' '.join(f'{u},{v}' for u,v,_,_ in first[method]))
                if writer is None:
                    writer=csv.DictWriter(stream,fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cases','whole','original','baseline_tiles','output'):
        p.add_argument(k,type=Path)
    p.add_argument('--tiled',type=Path)
    a=p.parse_args()
    run(a.cases,a.whole,a.tiled,a.output,a.original,a.baseline_tiles)
