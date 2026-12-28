"""List empirical operating points on calibration views only, never select on test."""
import argparse
import csv
import json
from pathlib import Path
from qc_metrics import evaluate, read


def sweep(labels,locations,scores,method):
    ids = {r['image'] for r in labels if r['split']=='cal' and r['label'] in ('NG','OK')}
    values = {float(r['score']) for r in scores if r['image'] in ids and r['method']==method}
    results = []
    for t in sorted(values|{0.,2.}):
        report = evaluate(labels,locations,scores,method,t,'cal')
        c = report['classification']
        if c['accuracy'] is None:
            raise ValueError('Need confirmed, scorable OK and NG calibration views')
        results.append(dict(method=method,threshold=t,manual_review=report['manual_review'],**c))
    return results


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('qc','locations','predictions','output'):
        p.add_argument(k,type=Path)
    p.add_argument('--method',choices=['raw','clahe','retinex'],default='raw')
    a = p.parse_args()
    rows = sweep(json.loads(a.qc.read_text(encoding='utf-8'))['records'],
                 read(a.locations),read(a.predictions),a.method)
    with a.output.open('x',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
