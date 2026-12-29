"""Paired perturbations on three fixed queries for each reference view."""
import csv
from pathlib import Path
import argparse
import cv2
import numpy as np
from PIL import Image


def build(images,masks,pairs,out,vertical=False):
    with pairs.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    selected = []
    for ref in sorted({r['reference'] for r in rows}):
        group = sorted((r for r in rows if r['reference']==ref),key=lambda r:(r['hold'],r['image']))
        selected.extend(group[:3])
    if vertical:
        used = {r['image'] for r in selected}
        selected = sorted((r for r in rows if r['image'] not in used and r['hold']=='0'),
                          key=lambda r:r['image'])
        if not selected:
            raise ValueError('No remaining non-held queries')
    for k in ('images','masks'):
        (out/k).mkdir(parents=True,exist_ok=False)
    with (out/'probes.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['image','reference','hold','parent','kind','x','y'])
        for i,row in enumerate(selected):
            name = row['image']
            rgb = np.asarray(Image.open(images/name).convert('RGB')).astype('float32')
            mask = Image.open(masks/name).convert('L')
            interior = cv2.distanceTransform((np.asarray(mask)>127).astype('uint8'),cv2.DIST_L2,5)
            gray = rgb.mean(2)
            yy,xx = np.where((interior>24)&(gray>=35)&(gray<=220))
            if not len(xx):
                raise ValueError('No interior probe point for '+name)
            j = np.random.default_rng(417+i).integers(len(xx))
            x,y = int(xx[j]),int(yy[j])
            ramp = np.linspace(.55,1.25,rgb.shape[1])[None,:,None]
            if i%2:
                ramp = ramp[:,::-1]
            if vertical:
                ramp = np.linspace(.55,1.25,rgb.shape[0])[:,None,None]
                if i%2:
                    ramp = ramp[::-1]
            for kind in ('light','line'):
                v = rgb.copy()
                if kind=='line':
                    if vertical:
                        v[y-20:y+21,x-1:x+2] += 32 if i%2 else -32
                    else:
                        v[y-1:y+2,x-20:x+21] += 32 if i%2 else -32
                dest = kind+'_'+name
                Image.fromarray(np.clip(v*ramp,0,255).round().astype('uint8')).save(out/'images'/dest)
                mask.save(out/'masks'/dest)
                scale = 518/max(mask.size)
                point = [round(t*scale)+(518-round(d*scale))//2 for t,d in zip((x,y),mask.size)]
                w.writerow([dest,row['reference'],row['hold'],name,kind,*point])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('images','masks','pairs','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--vertical',action='store_true')
    a=p.parse_args()
    build(a.images,a.masks,a.pairs,a.out,a.vertical)
