"""V5.4 frozen late fusion. Inputs are the V5.3 NPZ maps and probe manifest."""
import argparse
import csv
from pathlib import Path
import numpy as np
from layer_metrics import percentile,point


def normalize(h,mask):
    if not mask.any() or not np.isfinite(h[mask]).all():
        raise ValueError('No finite support')
    lo,hi = np.percentile(h[mask],[50,99])
    if hi<=lo:
        hi = h[mask].max()
    if hi<=lo:
        return np.zeros_like(h,dtype=float)
    return np.where(mask,(h-lo)/(hi-lo),0.)


def branches(path):
    with np.load(path,allow_pickle=False) as z:
        mask = z['keep']
        a,b = z['L12'],z['attention']
    u,v = normalize(a,mask),normalize(b,mask)
    maps = {'L12':a,'attention':b}
    for pct in (25,50,75):
        maps[f'L12_{pct}'] = (pct*u+(100-pct)*v)/100
    return mask,maps


def peaks(h,mask,radius=36):
    work = np.where(mask,h,-np.inf)
    result = []
    for _ in range(3):
        y,x = point(work)
        if not np.isfinite(work[y,x]) or work[y,x]<=0:
            break
        result.append((int(x),int(y)))
        d = 2*radius
        work[max(0,y-d):y+d+1,max(0,x-d):x+d+1] = -np.inf
    return result


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def run(original,modified,manifest,output,vertical=False):
    probes = {}
    for row in read(manifest):
        probes.setdefault(row['parent'],{})[row['kind']] = row
    items = [r for r in read(original/'scores.csv') if r['method']=='L12']
    if not items or not set(probes).issubset(r['image'] for r in items):
        raise ValueError('Missing parent')
    with output.open('x',newline='',encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow('image reference hold method peak_x peak_y shift_from_L12 light_shift light_pct line_pct gain top1 top3'.split())
        for row in items:
            n = row['image']
            mask,maps = branches(original/(n+'.npz'))
            if n in probes:
                r,t = (probes[n][k] for k in ('light','line'))
                for k in ('x','y','reference','hold'):
                    if r[k]!=t[k] or (k in row and row[k]!=r[k]):
                        raise ValueError('Inconsistent paired probes')
                x,y = int(r['x']),int(r['y'])
                m1,light = branches(modified/(r['image']+'.npz'))
                m2,line = branches(modified/(t['image']+'.npz'))
                if not np.array_equal(m1,mask) or not np.array_equal(m2,mask):
                    raise ValueError('Different foreground masks')
            for k,h in maps.items():
                if h.max()<=0 or (n in probes and min(light[k].max(),line[k].max())<=0):
                    raise ValueError('No positive peak for '+n+' '+k)
                delta = np.linalg.norm(point(h)-point(maps['L12']))/518
                metrics = ['']*6
                if n in probes:
                    shift = np.linalg.norm(point(light[k])-point(h))/518
                    a,b = [percentile(v[k].T,mask.T,y,x) if vertical else
                           percentile(v[k],mask,x,y) for v in (light,line)]
                    hits = [max(abs(i-x),abs(j-y))<=36 for i,j in peaks(line[k],mask)]
                    metrics = [shift,a,b,b-a,int(any(hits[:1])),int(any(hits))]
                w.writerow([n,row['reference'],row['hold'],k,*point(h)[::-1],delta,*metrics])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('original','modified','manifest','output'):
        p.add_argument(k,type=Path)
    p.add_argument('--vertical',action='store_true')
    a=p.parse_args()
    run(a.original,a.modified,a.manifest,a.output,a.vertical)
