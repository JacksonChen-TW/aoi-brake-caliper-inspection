"""V5.8 paired window and changed-pixel evaluation on matched maps."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from dual_branch import read,normalize
from candidate_union import ranked,combine,hit_rank
from tile_compare import maps


def projected(path):
    target = Image.open(path).convert('L')
    dims = tuple(round(t*518/max(target.size)) for t in target.size)
    canvas = Image.new('L',(518,518))
    canvas.paste(target.resize(dims,Image.Resampling.BOX),tuple((518-t)//2 for t in dims))
    return np.asarray(canvas)>0


def changed_percentile(h,mask,target):
    local = h[target & mask]
    if not len(local):
        return None
    center = local.mean()
    values = h[mask]
    return 100*float((values<center).mean()+.5*(values==center).mean())


def modified(path):
    with np.load(path,allow_pickle=False) as z:
        a,b,m,n = z['L12'],z['heat'],z['keep'],z['tmask']
    common = m & n
    mix = .5*(normalize(a,common)+normalize(b,common))
    return dict(L12=(a,m),tiles=(b,n),mix=(mix,common))


def windows(fields):
    choices = {k:ranked(h,m,k) for k,(h,m) in fields.items()}
    choices['union']=combine(choices['L12'],choices['tiles'])
    if len(choices['union'])<6:
        choices['union']=combine(ranked(*fields['L12'],'L12',limit=12),choices['tiles'])
    return choices


def evaluate(cases,results,whole,tiles,out):
    cached = {}
    with out.open('x',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('image parent reference kind radius strength changed method before_rank after_rank before_pct after_pct gain before_count after_count'.split())
        for row in read(cases/'cases.csv'):
            parent,name = row['parent'],row['image']
            if parent not in cached:
                base = maps(whole,tiles,parent)
                cached[parent] = base,windows(base)
            base,first = cached[parent]
            second = modified(results/(name+'.npz'))
            last = windows(second)
            target = projected(cases/'targets'/name)
            x,y = int(row['x518']),int(row['y518'])
            for k in first:
                before,after = [hit_rank(r[k],x,y) for r in (first,last)]
                values = [None]*3
                if k!='union':
                    if not np.array_equal(base[k][1],second[k][1]):
                        raise ValueError('Inconsistent support for '+name)
                    a,b = [changed_percentile(*s[k],target) for s in (base,second)]
                    if a is not None and b is not None:
                        values = [a,b,b-a]
                writer.writerow([name,parent,row['reference'],row['kind'],row['radius'],
                                 row['strength'],row['changed'],k,before,after,*values,
                                 len(first[k]),len(last[k])])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cases','results','whole','tiles','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    evaluate(a.cases,a.results,a.whole,a.tiles,a.out)
