"""Score local DINO tiles and blend them onto the V5.3 coordinate system."""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from spatial import register,match
from tile_bank import WIDTH,HEIGHT,TILE,STARTS,PATCH

SIDE=518


def mask518(path):
    mask = Image.open(path).convert('L')
    dims = tuple(round(d*SIDE/max(mask.size)) for d in mask.size)
    m = Image.new('L',(SIDE,SIDE))
    m.paste(mask.resize(dims,Image.Resampling.NEAREST),tuple((SIDE-d)//2 for d in dims))
    return np.asarray(m)>127


def tile_data(bank,i):
    begin = STARTS[i]//PATCH
    valid = bank['grid'][:,begin:begin+TILE//PATCH]
    y,x = np.where(valid)
    xy = np.column_stack([x+begin,y+(WIDTH-HEIGHT)//(2*PATCH)])
    xy = (xy*PATCH+PATCH/2)*SIDE/WIDTH
    return bank['tokens'][i][valid],xy,y,x+begin


def blend_weight(x,i):
    # Linear cross-fade evaluated at patch centers, in global crop coordinates.
    left = np.clip((TILE-(x+.5)*PATCH)/(TILE-STARTS[1]),0,1)
    return left if i==0 else 1-left


def score(query,ref,matrix,mask):
    reference = [tile_data(ref,i) for i in range(2)]
    rt = np.concatenate([v[0] for v in reference])
    rxy = np.concatenate([v[1] for v in reference])
    total = np.zeros_like(query['grid'],dtype=np.float32)
    mass = np.zeros_like(total)
    for i in range(2):
        tokens,xy,y,x = tile_data(query,i)
        if not len(tokens):
            continue
        distances = match(tokens,rt,xy,rxy,matrix,56)
        valid = np.isfinite(distances)
        y,x = y[valid],x[valid]
        weight = blend_weight(x,i)
        total[y,x] += distances[valid]*weight
        mass[y,x] += weight
    if not mass.any():
        raise ValueError('No corresponding reference patches')
    pad = (WIDTH-HEIGHT)//(2*PATCH)
    def resize(g):
        return cv2.resize(np.pad(g,((pad,pad),(0,0))),(SIDE,SIDE))
    support = resize(mass)
    keep = mask & (support>=.5)
    heat = np.where(keep,resize(total)/np.maximum(support,1e-6),0)
    if not keep.any() or heat.max()<=0:
        raise ValueError('No usable foreground peak')
    return heat,keep,float(np.count_nonzero(mass)/query['grid'].sum())


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in ('grid','tokens')}


def run(bank,masks,pairs,output,queries=None):
    with pairs.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    names={r['image'] for r in rows}
    if not rows or len(names)!=len(rows) or names.intersection(r['reference'] for r in rows):
        raise ValueError('Expect distinct queries separate from references')
    output.mkdir(parents=True,exist_ok=False)
    refs={}
    with (output/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('image reference hold peak_x peak_y coverage iou'.split())
        for r in rows:
            n,ref = r['image'],r['reference']
            if ref not in refs:
                refs[ref]=load(bank/(ref+'.npz')),mask518(masks/ref)
            b,rm=refs[ref]
            qm=mask518(masks/r.get('parent',n))
            matrix,_,iou=register(qm,rm)
            q=load((queries or bank)/(n+'.npz'))
            heat,keep,coverage=score(q,b,matrix,qm)
            np.savez_compressed(output/(n+'.npz'),heat=heat,keep=keep)
            w.writerow([n,ref,int(r['hold']!='0' or coverage<.9 or iou<.75),
                        *np.unravel_index(heat.argmax(),heat.shape)[::-1],coverage,iou])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('bank','masks','pairs','output'):
        p.add_argument(k,type=Path)
    p.add_argument('--queries',type=Path)
    a=p.parse_args()
    run(a.bank,a.masks,a.pairs,a.output,a.queries)
