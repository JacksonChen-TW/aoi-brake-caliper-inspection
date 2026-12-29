"""V5.8 matched synthetic sensitivity probes. No material or process calibration."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

TYPES = ('scratch','dent','pit','coating','stain')


def pattern(kind,radius,angle):
    y,x = np.mgrid[-32:33,-32:33]/radius
    u = x*np.cos(angle)+y*np.sin(angle)
    v = y*np.cos(angle)-x*np.sin(angle)
    r = np.hypot(u,v)
    theta = np.arctan2(v,u)
    if kind=='scratch':
        z = np.exp(-((v-.06*np.sin(4*u))/.10)**2)*np.clip((1-abs(u))*10,0,1)
    elif kind=='dent':
        z = (u+.12)*np.exp(-4*r*r)*np.clip(4*(1-r),0,1)
    elif kind=='pit':
        z = -.85*np.exp(-7*r*r)+.4*np.exp(-((r-.58)/.12)**2)
    elif kind=='coating':
        edge = .75+.10*np.cos(5*theta)+.09*np.sin(8*theta)
        z = np.clip((edge-r)*18,0,1)*(.86+.14*np.cos(15*u+10*v))
    elif kind=='stain':
        z = -np.exp(-2*(u*u+2*v*v))*(1+.15*np.sin(7*v+4*u))
    else:
        raise ValueError(kind)
    z[r>1]=0
    return z/np.max(abs(z))


def inject(rgb,mask,x,y,kind,radius,strength,angle):
    if min(x,y)<32 or x+32>=rgb.shape[1] or y+32>=rgb.shape[0]:
        raise ValueError('Probe too close to crop edge')
    roi = np.s_[y-32:y+33,x-32:x+33]
    z = pattern(kind,radius,angle)
    if np.any((z!=0)&~mask[roi]):
        raise ValueError('Probe exceeds foreground')
    color = [1.,.65,.30] if kind=='stain' else [1.,1.,1.]
    result = rgb.copy()
    result[roi] = np.clip(rgb[roi]+z[:,:,None]*strength*color,0,255).round().astype('uint8')
    changed = np.any(result!=rgb,axis=2)
    if not changed.any():
        raise ValueError('No visible change')
    return result,changed


def generate(images,masks,pairs,out):
    with pairs.open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['hold']=='0']
    if not rows:
        raise ValueError('No eligible queries')
    out.mkdir(parents=True,exist_ok=False)
    for d in ('images','targets','masks'):
        (out/d).mkdir()
    with (out/'cases.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('image parent reference hold kind radius strength x y x518 y518 changed'.split())
        for i,ref in enumerate(sorted({r['reference'] for r in rows})):
            name=min(r['image'] for r in rows if r['reference']==ref)
            if name==ref:
                raise ValueError('Reference overlap')
            rgb=np.asarray(Image.open(images/name).convert('RGB'))
            mask=np.asarray(Image.open(masks/name).convert('L'))>127
            inside=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)>28
            inside[:32]=inside[-32:]=False
            inside[:,:32]=inside[:,-32:]=False
            gray=rgb.mean(2)
            yy,xx=np.where(inside & (gray>=55) & (gray<=195))
            if not len(xx):
                raise ValueError('No midtone interior for '+name)
            j=np.random.default_rng(580+i).integers(len(xx))
            x,y=int(xx[j]),int(yy[j])
            scale=518/max(mask.shape)
            point=[round(t*scale)+(518-round(d*scale))//2 for t,d in zip((x,y),mask.shape[::-1])]
            for kind in TYPES:
                for radius in (10,24):
                    for strength in (20,50):
                        a,changed=inject(rgb,mask,x,y,kind,radius,strength,.35+.7*i)
                        key=f'{i}_{kind}_{radius}_{strength}.png'
                        Image.fromarray(a).save(out/'images'/key,compress_level=1)
                        Image.fromarray(changed.astype('uint8')*255).save(out/'targets'/key)
                        Image.fromarray(mask.astype('uint8')*255).save(out/'masks'/key)
                        w.writerow([key,name,ref,0,kind,radius,strength,x,y,*point,changed.sum()])
                        f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('images','masks','pairs','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    generate(a.images,a.masks,a.pairs,a.out)
