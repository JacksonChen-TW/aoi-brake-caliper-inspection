"""V4.16 local reference-only similarity transform on V4.15 review.csv."""
import argparse
import csv
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from structure_review import canvas, crop, gradient, register


def corr(a,b,mask):
    x,y = a[mask].astype(float),b[mask].astype(float)
    if len(x)<64 or min(x.std(),y.std())<5:
        return None
    return float(np.corrcoef(x,y)[0,1])


def fit(a,b):
    # b includes 16 pixels of context on every side.
    r = len(a)//2
    yy,xx = np.ogrid[-r:r,-r:r]
    ring = (np.maximum(abs(xx),abs(yy)) >= r//2)
    original = b[16:-16,16:-16]
    base = corr(a,original,ring)
    best = (base,0,1.,0,0)
    if base is None:
        return best,base,ring
    for angle in (0,-4,4,-8,8):
        for scale in (1.,.94,1.06):
            mat = cv2.getRotationMatrix2D((r+16,r+16),angle,scale)
            warped = cv2.warpAffine(b,mat,(len(b),len(b)))[10:-10,10:-10]
            scores = cv2.matchTemplate(warped,a,cv2.TM_CCOEFF_NORMED,mask=ring.astype('uint8'))
            scores[~np.isfinite(scores) | (np.abs(scores)>1.001)] = -1
            _,score,_,(u,v) = cv2.minMaxLoc(scores)
            if score>best[0]:
                best = (score,angle,scale,u-6,v-6)
    return best,base,ring


def apply_fit(array,params,nearest=False):
    _,angle,scale,u,v = params
    c = len(array)//2
    mat = cv2.getRotationMatrix2D((c,c),angle,scale)
    mat[:,2] -= (u,v)
    return cv2.warpAffine(array,mat,(2*c,2*c),
                          flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)[16:-16,16:-16]


def gate(row,base,score,old,new):
    if row['hold']!='0' or row['action'] in ('check_view','check_light'):
        return 'prior_hold'
    if base is None or score<.35 or score-base<.04:
        return 'weak_gain'
    if new<.6 or new<old-.01:
        return 'support'
    return 'refined'


def run(images,masks,review,output):
    with review.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r['pair'] for r in rows})!=len(rows):
        raise ValueError('Need distinct V4.15 windows')
    output.mkdir(parents=True,exist_ok=False)
    for (name,ref),group in groupby(rows,key=lambda t:(t['image'],t['reference'])):
        q,m,s,off = canvas(images,masks,name)
        b,n,_,_ = canvas(images,masks,ref)
        inv = cv2.invertAffineTransform(register(m,n)[0])
        b = cv2.warpAffine(b,inv,(518,518))
        n = cv2.warpAffine(n.astype('uint8'),inv,(518,518),flags=cv2.INTER_NEAREST)
        a,g = gradient(q,m),gradient(b,n)
        for row in group:
            x,y = [round(int(row[k])*s+t) for k,t in zip(('x','y'),off)]
            r = max(1,round(int(row['radius'])*s))
            u,v = x+int(row['dx']),y+int(row['dy'])
            def patch(array):
                return crop(array,u,v,r+16)
            target,source = crop(a,x,y,r),patch(g)
            params,base,ring = fit(target,source)
            score,angle,scale,tx,ty = params
            shared = crop(m,x,y,r) & apply_fit(patch(n),params,True).astype(bool)
            status = gate(row,base,score,float(row['support']),shared.mean())
            if status!='refined':
                params = (base,0,1.,0,0)
            before = corr(target,source[16:-16,16:-16],~ring)
            after = corr(target,apply_fit(source,params),~ring)
            panel = np.hstack([crop(q,x,y,r),crop(b,u,v,r),apply_fit(patch(b),params)])
            file = Path(row['pair']).name
            Image.fromarray(panel).resize((660,220)).save(output/file,quality=95)
            row.update(status=status,ring_old=base,ring_used=params[0],
                       center_old=before,center_used=after,angle=params[1],
                       scale=params[2],shift_x=params[3],shift_y=params[4],
                       support_used=shared.mean() if status=='refined' else float(row['support']))
    with (output/'alignment.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('images','masks','review','output'):
        p.add_argument(k,type=Path)
    args = p.parse_args()
    run(args.images,args.masks,args.review,args.output)
