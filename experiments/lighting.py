"""Controlled lighting experiment on fixed crops and V4.15 windows."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from spatial import describe, encoder, register
from fusion import field

METHODS = ('raw','clahe','retinex')


def normalize(rgb, method):
    if method == 'raw':
        return rgb.copy()
    y = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    if method == 'clahe':
        new = cv2.createCLAHE(2.,(8,8)).apply(y)
    elif method == 'retinex':
        f = y.astype('float32')+8
        light = cv2.GaussianBlur(f,(0,0),24)
        new = 114+70*np.log(f/light)
    else:
        raise ValueError(method)
    return np.clip(rgb.astype('float32')+(new.astype('float32')-y)[:,:,None],0,255).round().astype('uint8')


def analyze(images,masks,pairs,output,extract):
    with pairs.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    names = {r['image'] for r in rows}
    refs = {r['reference'] for r in rows}
    if not rows or len(names)!=len(rows) or names & refs:
        raise ValueError('Supply distinct queries separate from references')
    output.mkdir(parents=True,exist_ok=False)
    with (output/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow('image reference hold method score peak_x peak_y coverage iou'.split())
        for method in METHODS:
            folder = output/method
            folder.mkdir()
            for n in sorted(names|refs):
                if Path(n).name!=n or not n.endswith('.png'):
                    raise ValueError('Use flat PNG filenames')
                rgb = np.asarray(Image.open(images/n).convert('RGB'))
                Image.fromarray(normalize(rgb,method)).save(folder/n)
            bank = {n:describe(folder,masks,n,extract) for n in refs}
            for row in rows:
                n,ref = row['image'],row['reference']
                query = describe(folder,masks,n,extract)
                mat,_,iou = register(query[0],bank[ref][0])
                heat,support,coverage = field(query,bank[ref],mat)
                valid = query[0] & support
                heat[~valid] = 0
                if not valid.any():
                    raise ValueError('No matched pixels '+n)
                y,x = np.unravel_index(heat.argmax(),heat.shape)
                score = np.sort(heat[valid])[-int(np.ceil(valid.sum()*.01)):].mean()
                w.writerow([n,ref,row['hold'],method,float(score),x,y,coverage,iou])
                np.save(folder/(n+'.npy'),heat)
                f.flush()


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('images','masks','pairs','output'):
        p.add_argument(k,type=Path)
    p.add_argument('--model',default='facebook/dinov2-small')
    p.add_argument('--offline',action='store_true')
    args = p.parse_args()
    analyze(args.images,args.masks,args.pairs,args.output,encoder(args.model,args.offline))
