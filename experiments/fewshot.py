"""V4.2 paired validation-only reference-bank sensitivity study."""
import argparse
import csv
import hashlib
import random
from pathlib import Path
from statistics import mean, pstdev

from dino import encoder, features, distances, np


def write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def auc(ok, ng):
    return mean((int(x > y) + .5 * int(x == y)) for x in ng for y in ok)


def study(manifest, output, extract, views, shots=(1,2,4,8), repeats=5, size=518):
    if not views or len(set(views)) != len(views) or repeats < 1 or not shots or min(shots)<1:
        raise ValueError('Use unique views, positive shots and repeats')
    if size < 14 or size % 14:
        raise ValueError('Invalid grid size')
    parts, seen = {}, set()
    with manifest.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            pid, split, qc, view, usable = (row[k].strip() for k in
                                             ('part_id','split','qc','view','usable'))
            if not pid or not view or split not in ('train','val','test') or qc not in ('OK','NG') or usable not in ('0','1'):
                raise ValueError('Invalid manifest')
            s, label, images = parts.setdefault(pid,(split,qc,{}))
            if (s,label)!=(split,qc) or view in images:
                raise ValueError(f'Conflicting part or repeated view: {pid}')
            images[view] = None
            if split=='test' or view not in views or usable=='0':
                continue
            path = manifest.parent/row['image']
            digest = hashlib.sha256(path.read_bytes()).digest()
            if digest in seen:
                raise ValueError(f'Duplicate file: {path}')
            seen.add(digest)
            images[view] = path
    refs, queries, exclusions = [], [], []
    for pid,(split,qc,images) in sorted(parts.items()):
        if split=='test' or (split=='train' and qc!='OK'):
            continue
        missing = [v for v in views if not images.get(v)]
        if missing:
            exclusions.append(dict(part_id=pid,split=split,qc=qc,missing='|'.join(missing)))
        else:
            (refs if split=='train' else queries).append(pid)
    if len(refs)<max(shots):
        raise ValueError(f'Only {len(refs)} complete OK references; reduce --shots')
    if {parts[p][1] for p in queries}!={'OK','NG'}:
        raise ValueError('Need complete OK and NG validation parts')
    trials=[]
    for seed in range(repeats):
        order=random.Random(seed).sample(refs,len(refs))
        for k in sorted(set(shots)):
            trials.append((seed,k,order[:k]))
    selected=sorted({pid for _,_,bank in trials for pid in bank})
    scores=np.zeros((len(trials),len(queries)))
    # Min over reference images equals nearest neighbour in their union.
    for view in views:
        def tokens(pid):
            return features(parts[pid][2][view],extract,size)[0]
        bank={pid:tokens(pid) for pid in selected}
        for j,pid in enumerate(queries):
            q=tokens(pid)
            per_ref={r:distances(q,[t]) for r,t in bank.items()}
            count=(len(q)+99)//100
            for i,(_,_,ids) in enumerate(trials):
                d=np.minimum.reduce([per_ref[r] for r in ids])
                scores[i,j]=max(scores[i,j],float(np.sort(d)[-count:].mean()))
        del bank
    runs, cases, members, summary = [],[],[],[]
    for i,(seed,k,ids) in enumerate(trials):
        base=dict(seed=seed,shots=k)
        members.extend(dict(**base,part_id=p) for p in ids)
        ok,ng=[],[]
        for pid,score in zip(queries,scores[i]):
            qc=parts[pid][1]
            (ok if qc=='OK' else ng).append(score)
            cases.append(dict(**base,part_id=pid,qc=qc,score=score))
        runs.append(dict(**base,ok=len(ok),ng=len(ng),auroc=auc(ok,ng)))
    for k in sorted(set(shots)):
        values=[r['auroc'] for r in runs if r['shots']==k]
        unique=len({tuple(sorted(ids)) for _,n,ids in trials if n==k})
        summary.append(dict(shots=k,unique_banks=unique,repeats=repeats,mean_auc=mean(values),
                            sd_auc=pstdev(values),min_auc=min(values),max_auc=max(values),
                            excluded_val=sum(r['split']=='val' for r in exclusions)))
    output.mkdir(parents=True,exist_ok=False)
    for name,rows in [('summary',summary),('runs',runs),('scores',cases),('references',members),('excluded',exclusions)]:
        if rows:
            write(output/(name+'.csv'),rows)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--views',nargs='+',required=True)
    p.add_argument('--shots',nargs='+',type=int,default=[1,2,4,8])
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--model',default='facebook/dinov2-small')
    p.add_argument('--offline',action='store_true')
    a=p.parse_args()
    print(study(a.manifest,a.output,encoder(a.model,a.offline),a.views,a.shots,a.repeats))
