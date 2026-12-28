"""Evaluate frozen windows and fixed-threshold scores with independent QC annotations."""
import argparse
import csv
import json
import math
from pathlib import Path


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def ratio(a,b):
    return a/b if b else None


def confusion(pairs):
    tp,fp,tn,fn = (pairs.count(k) for k in [(True,True),(False,True),(False,False),(True,False)])
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,precision=ratio(tp,tp+fp),
                recall=ratio(tp,tp+fn),false_alarm=ratio(fp,fp+tn),
                accuracy=ratio(tp+tn,len(pairs)) if tp+fn and tn+fp else None)


def evaluate(labels,locations,scores,method='raw',threshold=None,subset='test'):
    if threshold is not None and (not math.isfinite(threshold) or not 0<=threshold<=2):
        raise ValueError('Expected a fixed distance in [0,2]')
    windows = {}
    for r in locations:
        windows.setdefault(r['image'],[]).append(r)
    pred = {r['image']:r for r in scores if r['method']==method}
    if len(pred)!=sum(r['method']==method for r in scores) or set(pred)!=set(windows) or not pred:
        raise ValueError('Prediction manifest mismatch')
    if len(labels)!=len(pred) or {r['image'] for r in labels}!=set(pred):
        raise ValueError('Supply exactly one QC record for each image')
    seen,parts = {},{}
    eligible = held = ng = hits1 = hits3 = points = covered = 0
    cases = []
    for row in labels:
        name = row['image']
        outcome = row['label']
        if row['part'].strip() and row['split'] in ('train','test','cal'):
            if seen.setdefault(row['part'].strip(),row['split'])!=row['split']:
                raise ValueError('Part crosses splits')
        if outcome in ('','REVIEW'):
            continue
        if outcome not in ('OK','NG'):
            raise ValueError('Invalid label')
        part = row['part'].strip()
        split = row['split']
        if not part or split not in ('cal','test','train'):
            raise ValueError('Supply a unique split per physical part')
        coords = row['points']
        if bool(coords)!=(outcome=='NG'):
            raise ValueError('Require points for NG views only')
        for x,y in coords:
            if not (0<=x<row['width'] and 0<=y<row['height']):
                raise ValueError('Invalid crop coordinates')
        if split!=subset:
            continue
        eligible+=1
        p = pred[name]
        score = float(p['score'])
        if not math.isfinite(score):
            raise ValueError('Nonfinite score')
        if (p['hold']!='0' or float(p['coverage'])<.90 or float(p['iou'])<.75 or
                any(r['hold']!='0' for r in windows[name])):
            held+=1
            continue
        positive = outcome=='NG'
        if positive:
            ng+=1
            matched = set()
            for x,y in coords:
                ranks = {int(r['rank']) for r in windows[name]
                         if max(abs(x-int(r['x'])),abs(y-int(r['y'])))<=int(r['radius'])}
                points+=1
                covered+=int(bool(ranks))
                matched.update(ranks)
            hits1+=int(1 in matched)
            hits3+=int(bool(matched))
        if threshold is not None:
            cases.append((positive,score>=threshold))
        parts.setdefault(part,[]).append(name)
    return dict(subset=subset,manifest_views=len(labels),
                unconfirmed=sum(r['label'] in ('','REVIEW') for r in labels),
                selected_views=eligible,manual_review=held,scorable_views=eligible-held,
                scorable_part_ids=len(parts),ng_views=ng,top1_hits=hits1,top3_hits=hits3,
                top1_rate=ratio(hits1,ng),top3_rate=ratio(hits3,ng),
                annotated_points=points,covered_points=covered,point_coverage=ratio(covered,points),
                score_method=method,threshold=threshold,
                classification=confusion(cases) if threshold is not None else None)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('qc',type=Path)
    p.add_argument('locations',type=Path)
    p.add_argument('predictions',type=Path)
    p.add_argument('--method',choices=['raw','clahe','retinex'],default='raw')
    p.add_argument('--threshold',type=float)
    p.add_argument('--subset',choices=['cal','test'],default='test')
    args = p.parse_args()
    print(json.dumps(evaluate(json.loads(args.qc.read_text(encoding='utf-8'))['records'],
                              read(args.locations),read(args.predictions),args.method,args.threshold,args.subset),
                     indent=2,allow_nan=False))
