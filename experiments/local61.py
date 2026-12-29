"""Native-resolution window scoring and optional V6.0 candidate fusion."""
from pathlib import Path
import csv
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter, maximum_filter, minimum_filter
from sklearn.ensemble import ExtraTreesClassifier
import joblib


def features(image, mask):
    gray = np.asarray(Image.open(image).convert('L'), dtype=np.float32)
    fg = np.asarray(Image.open(mask).convert('L')) > 127
    if gray.shape != fg.shape:
        raise ValueError('mask shape')
    y, x = np.where(minimum_filter(fg, 17)[4::8,4::8])
    y, x = 8*y+4, 8*x+4
    if not len(x):
        raise ValueError('empty interior')
    cols = []
    for size in (3, 9):
        residual = gray - uniform_filter(gray, size)
        for signal in (residual, -residual):
            peak = maximum_filter(signal, 17)[y,x]
            cols.extend([peak, peak/(1+uniform_filter(abs(residual), 45)[y,x])])
        for width in (17, 45):
            for power in (1, 2):
                cols.append(uniform_filter(abs(residual)**power, width)[y,x])
    for dy,dx in ((1,0),(0,1),(1,1),(1,-1)):
        diff = abs(gray - np.roll(gray,(dy,dx),(0,1)))
        cols.extend([maximum_filter(diff,17)[y,x],uniform_filter(diff,17)[y,x]])
    h,w = gray.shape
    scale = 518/max(w,h)
    points = np.rint(np.column_stack([x,y])*scale).astype(int) + [(518-round(w*scale))//2,(518-round(h*scale))//2]
    return np.column_stack(cols), points


def rank(model, sample, original=()):
    f, pts = sample
    scores = model.predict_proba(f)[:,1]
    order = np.argsort(-scores,kind='stable')
    result = list(original[:3])
    for i in order:
        x,y = map(int,pts[i])
        if all(max(abs(x-u),abs(y-v))>72 for u,v in result):
            result.append((x,y))
            if len(result)==6:
                break
    return result


def read(path):
    with open(path,encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def decode(s):
    return [tuple(map(int,p.split(','))) for p in s.split()]


def hit(pts, target):
    return next((i for i,(x,y) in enumerate(pts,1)
                 if max(abs(x-target[0]),abs(y-target[1]))<=36),0)


def run(root, base, out):
    out.mkdir(exist_ok=False)
    rows = [r for r in read(base) if r['method']=='lora']
    if len(rows)!=500 or {r['fold'] for r in rows}!=set('01234'):
        raise ValueError('Expected V6.0 five-fold results')
    truth = {r['image']:r for r in read(root/'cases.csv')}
    if set(truth)!={r['image'] for r in rows}:
        raise ValueError('Mismatched probes')
    for r in rows:
        if any(r[k]!=truth[r['image']][k] for k in ('parent','x518','y518','kind','zone')):
            raise ValueError('Mismatched metadata')
    groups = {}
    samples = {}
    training = []
    rng = np.random.default_rng(610)
    for i,r in enumerate(rows):
        parent, name = r['parent'], r['image']
        fold = int(r['fold'])
        if groups.setdefault(parent,fold)!=fold or name in samples:
            raise ValueError('invalid grouping')
        for n in (parent,name):
            if n not in samples:
                samples[n] = features(root/('crops' if n==parent else 'images')/n,root/'masks'/name)
        f,pts = samples[name]
        d = np.abs(pts-[int(r['x518']),int(r['y518'])]).max(1)
        pos = np.flatnonzero(d<=3)
        neg = rng.choice(np.flatnonzero(d>36),80,replace=False)
        if not len(pos):
            raise ValueError(name)
        training.append((fold,f[pos],np.vstack([samples[parent][0][pos],f[neg]])))
        if i%50==0:
            print(i,flush=True)
    results = []
    for fold in sorted(set(groups.values())):
        positive,negative = [np.vstack([t[j] for t in training if t[0]!=fold]) for j in (1,2)]
        model = ExtraTreesClassifier(n_estimators=48,min_samples_leaf=2,random_state=610,n_jobs=1)
        model.fit(np.vstack([positive,negative]),np.r_[np.ones(len(positive)),np.zeros(len(negative))])
        joblib.dump(model,out/f'fold{fold}.joblib',compress=3)
        cache = {}
        for r in rows:
            if int(r['fold'])!=fold:
                continue
            target = int(r['x518']),int(r['y518'])
            results.append(r)
            for method in ('local','fusion'):
                record = dict(r,method=method)
                for tag,n in [('before',r['parent']),('after',r['image'])]:
                    old = decode(r[tag+'_pts'])
                    if hit(old,target)!=int(r[tag+'_rank']):
                        raise ValueError('baseline mismatch')
                    if (n,method) not in cache:
                        cache[n,method] = rank(model,samples[n],old if method=='fusion' else ())
                    pts = cache[n,method]
                    record[tag+'_pts'] = ' '.join(f'{x},{y}' for x,y in pts)
                    record[tag+'_rank'] = hit(pts,target)
                    record[tag+'_count'] = len(pts)
                results.append(record)
        print('fold',fold,flush=True)
    with (out/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__=='__main__':
    import sys
    run(*map(Path,sys.argv[1:]))
