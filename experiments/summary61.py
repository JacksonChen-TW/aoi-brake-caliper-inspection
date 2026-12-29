"""Paired comparisons with same-image controls."""
import csv
import sys
from local61 import read, decode, hit


def summarize(rows):
    baseline = {r['image']:r for r in rows if r['method']=='lora'}
    keys = {(n,m) for n in baseline for m in ('lora','local','fusion')}
    if not keys or len(rows)!=len(keys) or {(r['image'],r['method']) for r in rows}!=keys:
        raise ValueError('missing or duplicate rows')
    for r in rows:
        b = baseline[r['image']]
        if any(r[k]!=b[k] for k in ('parent','kind','zone','fold','x518','y518')):
            raise ValueError('unpaired')
        for tag in ('before','after'):
            pts = decode(r[tag+'_pts'])
            if not len(pts)==int(r[tag+'_count'])<=6 or hit(pts,(int(r['x518']),int(r['y518'])))!=int(r[tag+'_rank']):
                raise ValueError('invalid windows')
    for group in ('all','kind','zone','fold','parent','radius','strength'):
        for v in (['all'] if group=='all' else sorted(set(r[group] for r in rows))):
            for m in ('lora','local','fusion'):
                s = [r for r in rows if r['method']==m and (group=='all' or r[group]==v)]
                for k in (1,3,6):
                    before = {r['image'] for r in s if 0<int(r['before_rank'])<=k}
                    after = {r['image'] for r in s if 0<int(r['after_rank'])<=k}
                    ref = {r['image'] for r in s if 0<int(baseline[r['image']]['after_rank'])<=k}
                    yield [group,v,m,k,len(s),len(before),len(after),len(after-before),
                           len(before-after),len(after-ref),len(ref-after)]


if __name__=='__main__':
    with open(sys.argv[2],'x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow('group value method k n before after gained lost wins_vs_lora losses_vs_lora'.split())
        w.writerows(summarize(read(sys.argv[1])))
