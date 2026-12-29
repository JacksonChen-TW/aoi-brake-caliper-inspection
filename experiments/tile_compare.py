"""Compare V5.3 L12 and tiled L12 with optional equal map fusion."""
import argparse
import csv
from pathlib import Path
import numpy as np
from dual_branch import normalize,peaks,read
from layer_metrics import percentile,point


def maps(original,tiles,name):
    with np.load(original/(name+'.npz'),allow_pickle=False) as a, \
            np.load(tiles/(name+'.npz'),allow_pickle=False) as b:
        m,n = a['keep'],b['keep']
        x,y = a['L12'],b['heat']
    common = m & n
    mix = np.where(common,.5*normalize(x,common)+.5*normalize(y,common),0.)
    return {'L12':(x,m),'tiles':(y,n),'mix':(mix,common)}


def seam_fraction(h,mask):
    # Fraction of top 5% in the 20% wide overlap versus foreground area there.
    overlap = abs(np.arange(518)+.5-259)<51.8
    top = mask & (h>=np.percentile(h[mask],95))
    return (top & overlap).sum()/top.sum(),(mask & overlap).sum()/mask.sum()


def measure(h,light,line,x,y,vertical):
    a,m = light
    b,n = line
    if not np.array_equal(m,n):
        raise ValueError('Support changed between probes')
    if min(a.max(),b.max())<=0:
        raise ValueError('No probe peak')
    p,q = [percentile(v.T,m.T,y,x) if vertical else percentile(v,m,x,y) for v in (a,b)]
    hits = [max(abs(i-x),abs(j-y))<=36 for i,j in peaks(b,n)]
    return [np.linalg.norm(point(h)-point(a))/518,p,q,q-p,int(any(hits[:1])),int(any(hits))]


def run(original,tiles,old_probes,new_probes,manifest,output,vertical=False):
    probes = {}
    for r in read(manifest):
        probes.setdefault(r['parent'],{})[r['kind']] = r
    rows = read(tiles/'scores.csv')
    old = {r['image']:r for r in read(original/'scores.csv') if r['method']=='L12'}
    if not rows or {r['image'] for r in rows}!=set(old) or not probes.keys()<=old.keys():
        raise ValueError('Different source images')
    with output.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow('image reference hold method peak_x peak_y shift_from_L12 light_shift light_pct line_pct gain top1 top3 overlap_top5 overlap_area'.split())
        for r in rows:
            name=r['image']
            if r['reference']!=old[name]['reference']:
                raise ValueError('Reference changed')
            results=maps(original,tiles,name)
            if name in probes:
                s,t = probes[name]['light'],probes[name]['line']
                if s['reference']!=r['reference'] or any(s[k]!=t[k] for k in ('reference','x','y')):
                    raise ValueError('Different probe geometry or reference')
                light,line=[maps(old_probes,new_probes,v['image']) for v in (s,t)]
            for key,(h,m) in results.items():
                if h.max()<=0:
                    raise ValueError('Empty anomaly map')
                extra=['']*6
                if name in probes:
                    extra=measure(h,light[key],line[key],int(s['x']),int(s['y']),vertical)
                shift=np.linalg.norm(point(h)-point(results['L12'][0]))/518
                w.writerow([name,r['reference'],r['hold'],key,*point(h)[::-1],
                            shift,*extra,*seam_fraction(h,m)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('original','tiles','old_probes','new_probes','manifest','output'):
        p.add_argument(k,type=Path)
    p.add_argument('--vertical',action='store_true')
    a=p.parse_args()
    run(a.original,a.tiles,a.old_probes,a.new_probes,a.manifest,a.output,a.vertical)
