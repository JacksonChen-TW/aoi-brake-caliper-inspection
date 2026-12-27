"""V4.3: compare frozen and mean-aligned DINO embeddings by view."""
import argparse
import csv
import hashlib
from pathlib import Path

from fewshot import auc, write
from dino import encoder, features, distances, np


def align(tokens, shift):
    shifted = tokens + shift
    norm = np.linalg.norm(shifted, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm < 1e-8).any():
        raise ValueError('Invalid aligned features')
    return shifted / norm


def compare(manifest, output, extract, views, threshold, size=518):
    if not views or len(set(views)) != len(views) or not 0 < threshold <= 2 or size < 14 or size % 14:
        raise ValueError('Check views, threshold and grid size')
    groups, seen = {}, set()
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        for r in csv.DictReader(stream):
            pid, view, split, domain, qc, usable = (r[k].strip() for k in
                ('part_id','view','split','domain','qc','usable'))
            if (not pid or not view or domain not in ('lab','factory') or
                    split not in ('train','val','test') or qc not in ('OK','NG') or usable not in ('0','1')):
                raise ValueError('Invalid manifest')
            s, d, label, images = groups.setdefault(pid,(split,domain,qc,{}))
            if (s,d,label)!=(split,domain,qc) or view in images:
                raise ValueError(f'Conflicting part or view: {pid}')
            images[view] = None
            if split=='test' or view not in views or usable=='0':
                continue
            path = manifest.parent/r['image']
            digest = hashlib.sha256(path.read_bytes()).digest()
            if digest in seen:
                raise ValueError(f'Duplicate file: {path}')
            seen.add(digest)
            images[view] = path
    targets = [p for p,(s,d,_,_) in groups.items() if (s,d)==('val','factory')]
    complete = [p for p in targets if all(groups[p][3].get(v) for v in views)]
    if {groups[p][2] for p in complete} != {'OK','NG'}:
        raise ValueError('Need complete factory validation OK and NG parts')
    scores = {p:dict(raw=0., aligned=0.) for p in complete}
    logs = []
    for view in views:
        def tokens(path):
            return features(path,extract,size)[0]
        def train(domain):
            return (tokens(images[view]) for s,d,q,images in groups.values()
                    if (s,d,q)==('train',domain,'OK') and images.get(view))
        bank = list(train('lab'))
        factory = [t.mean(0) for t in train('factory')]
        if not bank or not factory:
            raise ValueError(f'Missing OK training references for {view}')
        shift = np.mean([t.mean(0) for t in bank],0) - np.mean(factory,0)
        logs.append(dict(view=view,lab=len(bank),factory=len(factory),shift_norm=np.linalg.norm(shift)))
        for pid in complete:
            q = tokens(groups[pid][3][view])
            for name, t in [('raw',q), ('aligned',align(q,shift))]:
                dist = distances(t,bank)
                value = float(np.sort(dist)[-((len(t)+99)//100):].mean())
                scores[pid][name] = max(scores[pid][name],value)
    cases = []
    for pid in targets:
        row = dict(part_id=pid,qc=groups[pid][2],missing='|'.join(v for v in views if not groups[pid][3].get(v)))
        for name in ('raw','aligned'):
            value = scores.get(pid,{}).get(name)
            row[name] = value
            row[name+'_review'] = int(value is None or value>=threshold)
        cases.append(row)
    summary = []
    for name in ('raw','aligned'):
        ok, ng = [[r for r in cases if r['qc']==label] for label in ('OK','NG')]
        key = name+'_review'
        summary.append(dict(method=name,threshold=threshold,ok=len(ok),ng=len(ng),
                            ok_review=sum(r[key] for r in ok),ng_missed=sum(1-r[key] for r in ng),
                            incomplete=len(targets)-len(complete),
                            complete_auc=auc(*[[r[name] for r in group if not r['missing']] for group in (ok,ng)])))
    output.mkdir(parents=True,exist_ok=False)
    for name, rows in [('summary',summary),('parts',cases),('alignment',logs)]:
        write(output/(name+'.csv'),rows)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--views',nargs='+',required=True)
    p.add_argument('--threshold',type=float,required=True)
    p.add_argument('--model',default='facebook/dinov2-small')
    p.add_argument('--offline',action='store_true')
    a=p.parse_args()
    print(compare(a.manifest,a.output,encoder(a.model,a.offline),a.views,a.threshold))
