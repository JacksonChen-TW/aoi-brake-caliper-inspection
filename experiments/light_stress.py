"""Native-resolution paired photometric probes, separate from DINO inference."""
import argparse
import csv
import hashlib
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from lighting import METHODS, normalize


def probes(rgb, mask, rows, seed):
    h,w = mask.shape
    rng = np.random.default_rng(seed)
    f = rgb.astype('float32')
    variants = [rgb]
    for ramp in (np.linspace(.55,1.25,w),np.linspace(1.25,.55,w)):
        variants.append(np.clip(f*ramp[None,:,None],0,255).round().astype('uint8'))
    variants.append(np.clip(f+rng.normal(0,2,(h,w,1)),0,255).round().astype('uint8'))
    lines = np.zeros_like(mask)
    regions = []
    yy,xx = np.ogrid[:h,:w]
    for row in rows:
        x,y,r = (int(row[k]) for k in ('x','y','radius'))
        roi = mask & (abs(xx-x)<r) & (abs(yy-y)<r)
        line = roi & (abs(yy-y)<=10) & (xx>=x) & (xx<x+2)
        if not line.any():
            raise ValueError('Line outside foreground')
        regions.append((roi,line))
        lines |= line
    for delta in (18,-18):
        variants.append(np.clip(f+lines[:,:,None]*delta,0,255).astype('uint8'))
    for method in METHODS:
        gray = [cv2.cvtColor(normalize(v,method),cv2.COLOR_RGB2GRAY).astype('float32')
                for v in variants]
        baseline = gray[0]
        for row,(roi,line) in zip(rows,regions):
            def mae(i,where):
                return float(np.abs(gray[i][where]-baseline[where]).mean())
            yield [row['image'],row['rank'],method,(mae(1,roi)+mae(2,roi))/2,
                   mae(3,roi),mae(4,line),mae(5,line),int(line.sum())]


def run(images,masks,locations,output):
    with locations.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r:r['image'])
    with output.open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow('image rank method light_mae noise_mae bright_line dark_line pixels'.split())
        for name,group in groupby(rows,key=lambda r:r['image']):
            rgb = np.asarray(Image.open(images/name).convert('RGB'))
            mask = np.asarray(Image.open(masks/name).convert('L'))>127
            seed = int(hashlib.sha256(name.encode()).hexdigest()[:8],16)
            w.writerows(probes(rgb,mask,list(group),seed))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('images','masks','locations','output'):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    run(a.images,a.masks,a.locations,a.output)
