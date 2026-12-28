"""V4.15: compare V4.14 windows against aligned OK structure, without deleting any."""
import argparse
import csv
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from spatial import register


def canvas(images, masks, name):
    image = Image.open(images/name).convert('RGB')
    mask = Image.open(masks/name).convert('L')
    if mask.size != image.size:
        raise ValueError('Mismatched mask')
    scale = 518/max(image.size)
    dims = tuple(round(s*scale) for s in image.size)
    offset = tuple((518-s)//2 for s in dims)
    rgb = Image.new('RGB',(518,518))
    rgb.paste(image.resize(dims),offset)
    m = Image.new('L',(518,518))
    m.paste(mask.resize(dims,Image.Resampling.NEAREST),offset)
    return np.asarray(rgb), np.asarray(m)>127, scale, offset


def gradient(rgb, mask):
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(5,5),1)
    g = cv2.magnitude(*(cv2.Sobel(gray,cv2.CV_32F,x,y) for x,y in [(1,0),(0,1)]))
    inner = cv2.erode(mask.astype('uint8'),np.ones((7,7),np.uint8),borderValue=0)
    return np.minimum(g,180)*inner


def crop(array,x,y,r):
    padded = np.pad(array,[(r,r),(r,r)]+[(0,0)]*(array.ndim-2))
    return padded[y:y+2*r,x:x+2*r]


def compare(a,b,x,y,r):
    search = 24
    template = crop(a,x,y,r)
    region = crop(b,x,y,r+search)
    if template.std()<8:
        return 0.,0.,0,0
    scores = cv2.matchTemplate(region,template,cv2.TM_CCOEFF_NORMED)
    _,best,_,(u,v) = cv2.minMaxLoc(scores)
    scores[max(0,v-6):v+7,max(0,u-6):u+7] = -1
    return best,float(best-scores.max()),u-search,v-search


def decision(hold,bright,edge,sim,gap,coverage,dx,dy):
    if hold:
        return 'check_view'
    if bright:
        return 'check_light'
    if edge or coverage<.6 or max(abs(dx),abs(dy))>=24:
        return 'check_support'
    if sim>=.6 and gap>=.08:
        return 'similar'
    return 'keep'


def run(images,masks,locations,output):
    with locations.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows or any(not r['rank'] for r in rows):
        raise ValueError('Expected V4.14 candidates with coordinates')
    output.mkdir(parents=True,exist_ok=False)
    results = []
    for name, group in groupby(rows,key=lambda row: row['image']):
        group = list(group)
        ref = group[0]['reference']
        if ref==name or any(row['reference']!=ref for row in group):
            raise ValueError('Check reference')
        q,m,s,off = canvas(images,masks,name)
        b,n,_,_ = canvas(images,masks,ref)
        matrix,_,iou = register(m,n)
        inv = cv2.invertAffineTransform(matrix)
        b = cv2.warpAffine(b,inv,(518,518))
        n = cv2.warpAffine(n.astype('uint8'),inv,(518,518),flags=cv2.INTER_NEAREST)>0
        a,g = gradient(q,m),gradient(b,n)
        for row in group:
            x,y = [round(int(row[k])*s+t) for k,t in zip(('x','y'),off)]
            r = max(1,round(int(row['radius'])*s))
            sim,gap,dx,dy = compare(a,g,x,y,r)
            left,right = crop(q,x,y,r),crop(b,x+dx,y+dy,r)
            qm = crop(m,x,y,r)
            support = (qm & crop(n,x+dx,y+dy,r)).mean()
            white = ((left.min(2)>=240)&qm).sum()/max(1,qm.sum())
            action = decision(row['hold']!='0' or iou<.75, white>=.02 or int(row['bright']),
                              int(row['edge']),sim,gap,support,dx,dy)
            raw = float(row['heat'])*(.65+.35*float(row['texture']))
            file = f'{len(results):03}.jpg'
            Image.fromarray(np.hstack([left,right])).resize((400,200)).save(output/file,quality=95)
            results.append(dict(**row, similarity=sim, gap=gap, dx=dx, dy=dy,
                                support=support, white=white, action=action,
                                before=raw, after=raw*(.8 if action=='similar' else 1), pair=file))
        batch = results[-len(group):]
        for j,item in enumerate(sorted(batch,key=lambda t:-t['after']),1):
            item['priority'] = j
    with (output/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('images','masks','locations','output'):
        p.add_argument(k,type=Path)
    args = p.parse_args()
    run(args.images,args.masks,args.locations,args.output)
