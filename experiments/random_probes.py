"""V5.9 spatially randomized, brightness-stratified DINOv2 probes."""
import argparse
import csv
import itertools
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from synthetic_defects import TYPES,inject
from spatial import describe,encoder,register
from fusion import field
from candidate_union import ranked,read


def select(rows,count,rng):
    groups={}
    for row in sorted(rows,key=lambda r:r['image']):
        if row['hold']=='0' and row['image']!=row['reference']:
            groups.setdefault(row['reference'],[]).append(row)
    if count<1 or count>sum(map(len,groups.values())):
        raise ValueError('Insufficient eligible views')
    for g in groups.values():
        rng.shuffle(g)
    return [r for batch in itertools.zip_longest(*groups.values()) for r in batch if r][:count]


def design(rgb,mask,idx,rng):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    local=cv2.blur(gray.astype('float32'),(13,13))
    inside=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)>25
    inside[:32]=inside[-32:]=False
    inside[:,:32]=inside[:,-32:]=False
    inside &= (gray>=8)&(gray<=247)
    if inside.sum()<400:
        raise ValueError('Too little usable foreground')
    low,mid,high=np.percentile(local[inside],[20,70,80])
    pools=[np.argwhere(inside&(local>=low)&(local<=mid)),np.argwhere(inside&(local>=high))]
    used=[]
    for j,(kind,radius,strength) in enumerate(itertools.product(TYPES,(10,24),(20,50))):
        bright=(idx+j//4+j//2+j)%2
        pool=pools[bright]
        for trial in range(1000):
            y,x=map(int,pool[rng.integers(len(pool))])
            if all((x-u)**2+(y-v)**2>=24**2 for u,v in used):
                break
        else:
            raise ValueError('Not enough spaced targets')
        used.append((x,y))
        angle=float(rng.uniform(0,2*np.pi))
        yield dict(kind=kind,radius=radius,strength=strength,angle=angle,
                   zone='bright' if bright else 'mid',gray13=round(float(local[y,x]),2),
                   x=x,y=y)


def generate(images,masks,pairs,out,count=25,seed=590):
    rng=np.random.default_rng(seed)
    selected=select(read(pairs),count,rng)
    out.mkdir(parents=True,exist_ok=False)
    for d in ('images','masks','targets'):
        (out/d).mkdir()
    with (out/'cases.csv').open('x',newline='') as f:
        for idx,row in enumerate(selected):
            name=row['image']
            rgb=np.asarray(Image.open(images/name).convert('RGB'))
            mask=np.asarray(Image.open(masks/name).convert('L'))>127
            for j,case in enumerate(design(rgb,mask,idx,rng)):
                x,y=case['x'],case['y']
                a,target=inject(rgb,mask,x,y,case['kind'],case['radius'],case['strength'],case['angle'])
                key=f'{idx:03}_{j:02}.png'
                scale=518/max(mask.shape)
                xy=[round(v*scale)+(518-round(s*scale))//2 for v,s in zip((x,y),mask.shape[::-1])]
                r=dict(image=key,parent=name,reference=row['reference'],hold=0,**case,
                       x518=xy[0],y518=xy[1],changed=int(target.sum()))
                Image.fromarray(a).save(out/'images'/key,compress_level=1)
                Image.fromarray(mask.astype('uint8')*255).save(out/'masks'/key,compress_level=1)
                Image.fromarray(target.astype('uint8')*255).save(out/'targets'/key,compress_level=1)
                if idx==j==0:
                    writer=csv.DictWriter(f,fieldnames=list(r))
                    writer.writeheader()
                writer.writerow(r)
                f.flush()


def infer(images,masks,cases,output,extract):
    refs={}
    output.mkdir(parents=True,exist_ok=True)
    for r in read(cases/'cases.csv'):
        n,ref=r['image'],r['reference']
        dest=output/(n+'.npz')
        if dest.exists():
            continue
        if ref not in refs:
            refs[ref]=describe(images,masks,ref,extract)
        b=refs[ref]
        q=describe(cases/'images',cases/'masks',n,extract)
        mat,_,iou=register(q[0],b[0])
        h,support,cov=field(q,b,mat)
        keep=q[0]&support
        if iou<.75 or cov<.9 or not keep.any():
            raise ValueError('Unreliable registration '+n)
        tmp=dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,keep=keep,L12=np.where(keep,h,0))
        tmp.replace(dest)
        print(n,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('images','masks','pairs','cases'):
        p.add_argument(k,type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--count',type=int,default=25)
    p.add_argument('--seed',type=int,default=590)
    a=p.parse_args()
    if a.model and a.output:
        infer(a.images,a.masks,a.cases,a.output,encoder(str(a.model),True))
    elif a.model or a.output:
        p.error('Supply both --model and --output')
    else:
        generate(a.images,a.masks,a.pairs,a.cases,a.count,a.seed)
