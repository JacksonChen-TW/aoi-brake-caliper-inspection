"""V5.7: frozen whole-image top three, then spatially distinct tiled peaks."""
import argparse
import csv
from pathlib import Path
import numpy as np
from tile_compare import maps,read

RADIUS = 36
LIMIT = 6


def ranked(heat,mask,source,limit=LIMIT):
    work = np.where(mask & np.isfinite(heat),heat,-np.inf)
    out = []
    for rank in range(1,limit+1):
        y,x = map(int,np.unravel_index(work.argmax(),work.shape))
        if work[y,x]<=0:
            break
        out.append((x,y,source,rank))
        d = 2*RADIUS
        work[max(0,y-d):y+d+1,max(0,x-d):x+d+1] = -np.inf
    return out


def combine(full,tiles):
    result = list(full[:3])
    for candidate in tiles+full[3:]:
        if len(result)>=LIMIT:
            break
        x,y = candidate[:2]
        if all(max(abs(x-u),abs(y-v))>2*RADIUS for u,v,_,_ in result):
            result.append(candidate)
    return result


def hit_rank(candidates,x,y):
    return next((i for i,(u,v,_,_) in enumerate(candidates,1)
                 if max(abs(x-u),abs(y-v))<=RADIUS),0)


def run(original,tiles,output,manifest=None):
    records = read(tiles/'scores.csv')
    base = {r['image']:r for r in read(original/'scores.csv') if r['method']=='L12'}
    if not records or len(records)!=len(base) or {r['image'] for r in records}!=set(base):
        raise ValueError('Inconsistent map inventories')
    probes = {}
    if manifest:
        probes = {r['image']:r for r in read(manifest) if r['kind']=='line'}
        if not probes or not probes.keys()<=base.keys():
            raise ValueError('Missing probes')
    output.mkdir(parents=True,exist_ok=False)
    with (output/'windows.csv').open('x',newline='') as f, (output/'results.csv').open('x',newline='') as g:
        w,s = csv.writer(f),csv.writer(g)
        w.writerow('image method rank x y source source_rank'.split())
        s.writerow('image reference hold method count first_hit'.split())
        for r in records:
            n=r['image']
            if manifest and n not in probes:
                continue
            if base[n]['reference']!=r['reference'] or (manifest and probes[n]['reference']!=r['reference']):
                raise ValueError('Reference changed')
            fields=maps(original,tiles,n)
            candidates={k:ranked(h,m,k) for k,(h,m) in fields.items()}
            candidates['union']=combine(candidates['L12'],candidates['tiles'])
            if len(candidates['union'])<LIMIT:
                # Only extend the whole-image reserve if the first six failed.
                reserve=ranked(*fields['L12'],'L12',limit=2*LIMIT)
                candidates['union']=combine(reserve,candidates['tiles'])
            for method,points in candidates.items():
                for i,p in enumerate(points,1):
                    w.writerow([n,method,i,*p])
                hit = hit_rank(points,int(probes[n]['x']),int(probes[n]['y'])) if manifest else ''
                hold = int(r['hold']!='0' or base[n]['hold']!='0' or len(points)<LIMIT)
                s.writerow([n,r['reference'],hold,method,len(points),hit])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('original','tiles','output'):
        p.add_argument(k,type=Path)
    p.add_argument('--manifest',type=Path)
    a=p.parse_args()
    run(a.original,a.tiles,a.output,a.manifest)
