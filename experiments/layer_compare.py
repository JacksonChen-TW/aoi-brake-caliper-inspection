"""Frozen DINO layer, weighting and local attention ablation."""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from spatial import register

METHODS = ('L3','L6','L9','L12','equal','adaptive','attention')


def attend(query,ref,near,temp=.05):
    if temp<=0 or not near.any(1).all():
        raise ValueError('Positive temperature and nonempty neighborhoods required')
    sim = query@ref.T
    logits = np.where(near,sim,-np.inf)
    best = logits.max(1)
    prob = np.exp((logits-best[:,None])/temp)
    prob /= prob.sum(1,keepdims=True)
    context = prob@ref
    soft = (context*query).sum(1)/np.maximum(np.linalg.norm(context,axis=1),1e-8)
    return np.clip(1-best,0,2),np.clip(1-soft,0,2)


def standardize(d):
    center = np.median(d,axis=0)
    spread = np.maximum(np.median(abs(d-center),axis=0)*1.4826,.01)
    return np.clip((d-center)/spread,0,8)


def combine(hard,soft):
    z = standardize(hard)
    # Weight layers by agreement with the across-layer median response.
    weights = 1/(.25+np.abs(z-np.median(z,axis=1,keepdims=True)).mean(0))
    weights /= weights.sum()
    return np.column_stack([hard,z.mean(1),z@weights,standardize(soft)@weights]),weights


def maps_for(q,b):
    matrix,_,iou = register(q['mask'],b['mask'])
    xy = q['xy']
    projected = xy@matrix[:,:2].T+matrix[:,2]
    near = ((projected[:,None]-b['xy'])**2).sum(2)<=56**2
    valid = near.any(1)
    if not valid.any():
        raise ValueError('No matched patches')
    matches = [attend(q['t'][valid,k],b['t'][:,k],near[valid]) for k in range(4)]
    hard,soft = (np.column_stack(v) for v in zip(*matches))
    scores,weights = combine(hard,soft)
    y,x = xy[valid,::-1].T//14
    grid = np.zeros((37,37),np.float32)
    grid[y,x] = 1
    support = cv2.resize(grid,(518,518))
    keep = q['mask'] & (support>=.5)
    maps = {}
    for method,values in zip(METHODS,scores.T):
        grid[y,x] = values
        h = cv2.resize(grid,(518,518))/np.maximum(support,1e-6)
        maps[method] = np.where(keep,h,0)
    return maps,keep,weights,iou,valid.mean()


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def run(bank,pairs,output,queries=None):
    with pairs.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    names = {r['image'] for r in rows}
    if not names or len(names)!=len(rows) or names.intersection(r['reference'] for r in rows):
        raise ValueError('Require distinct query and reference names')
    output.mkdir(parents=True,exist_ok=False)
    refs = {n:load(bank/(n+'.npz')) for n in {r['reference'] for r in rows}}
    with (output/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('image reference hold method score peak_x peak_y w3 w6 w9 w12 iou coverage'.split())
        for r in rows:
            name,ref = r['image'],r['reference']
            maps,keep,weights,iou,coverage = maps_for(load((queries or bank)/(name+'.npz')),refs[ref])
            np.savez_compressed(output/(name+'.npz'),keep=keep,**maps)
            for method,h in maps.items():
                y,x = np.unravel_index(h.argmax(),h.shape)
                score = np.sort(h[keep])[-int(np.ceil(keep.sum()*.01)):].mean()
                w.writerow([name,ref,r['hold'],method,score,x,y,*weights,iou,coverage])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('bank','pairs','output'):
        p.add_argument(k,type=Path)
    p.add_argument('--queries',type=Path)
    a=p.parse_args()
    run(a.bank,a.pairs,a.output,a.queries)
