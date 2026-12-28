"""V4.9–4.10: silhouette registration and local DINO retrieval."""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from dino import encoder


def overlap(a,b):
    return np.count_nonzero(a & b)/max(1,np.count_nonzero(a | b))


def register(mask, ref):
    # Map query coordinates into reference space without resampling the RGB input.
    def describe(m):
        y,x=np.where(m)
        if not len(x):
            raise ValueError('Empty silhouette')
        return np.array([x.mean(),y.mean()]),len(x)
    center,area=describe(mask)
    target,other=describe(ref)
    before=overlap(mask,ref)
    best=(before,np.eye(2,3))
    small=cv2.resize(mask.astype('uint8'),(128,128),interpolation=cv2.INTER_NEAREST)
    fixed=cv2.resize(ref.astype('uint8'),(128,128),interpolation=cv2.INTER_NEAREST)
    for angle in range(-24,25,2):
        for scale in (.96,1.,1.04):
            mat=cv2.getRotationMatrix2D(tuple(center),angle,scale*np.sqrt(other/area))
            mat[:,2]+=target-center
            low=mat.copy()
            low[:,2]*=128/mask.shape[0]
            score=overlap(cv2.warpAffine(small,low,(128,128),flags=cv2.INTER_NEAREST),fixed)
            if score>best[0]:
                best=(score,mat)
    mat=best[1]
    after=overlap(cv2.warpAffine(mask.astype('uint8'),mat,mask.shape[::-1],flags=cv2.INTER_NEAREST),ref)
    return (mat,before,after) if after>before else (np.eye(2,3),before,before)


def match(q,ref,xy,refxy,mat,radius):
    projected=xy@mat[:,:2].T+mat[:,2]
    near=((projected[:,None]-refxy)**2).sum(-1)<=radius**2
    valid=near.any(1)
    scores=np.full(len(q),np.nan)
    scores[valid]=np.clip(1-np.where(near,q@ref.T,-np.inf).max(1)[valid],0,2)
    return scores


def describe(folder,masks,name,extract,size=518):
    image=Image.open(folder/name).convert('RGB')
    mask=Image.open(masks/name).convert('L')
    if image.size!=mask.size:
        raise ValueError('Mask dimensions do not match')
    if size < 14 or size % 14:
        raise ValueError("Expected multiple of 14")
    grid=size//14
    w,h=image.size
    ratio=size/max(w,h)
    dims=round(w*ratio),round(h*ratio)
    off=((size-dims[0])//2,(size-dims[1])//2)
    canvas=Image.new('RGB',(size,size),(124,116,104))
    m=Image.new('L',(size,size))
    m.paste(mask.resize(dims,Image.Resampling.NEAREST),off)
    canvas.paste(image.resize(dims,Image.Resampling.BICUBIC),off,mask.resize(dims,Image.Resampling.NEAREST))
    valid=np.asarray(m.resize((grid,grid),Image.Resampling.BOX))>=153
    if not valid.any():
        raise ValueError('No foreground patches: '+name)
    t=extract(canvas)[valid.ravel()]
    t=t/np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-9)
    return np.asarray(m)>127, t, np.argwhere(valid)[:,::-1]*14+7,canvas


def run(folder,masks,pairs,output,extract):
    output.mkdir(parents=True,exist_ok=False)
    refs={}
    rows=[]
    with pairs.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            name,ref=row['image'],row['reference']
            if name==ref:
                raise ValueError('Self reference')
            if ref not in refs:
                refs[ref]=describe(folder,masks,ref,extract)
            rm,rt,rxy,_=refs[ref]
            m,t,xy,canvas=describe(folder,masks,name,extract)
            mat,pre,post=register(m,rm)
            scores=match(t,rt,xy,rxy,mat,56)
            valid=np.isfinite(scores)
            ok=post>=.75 and valid.mean()>=.90
            result=dict(image=name,reference=ref,iou_before=round(pre,4),iou_after=round(post,4),
                        coverage=round(valid.mean(),4),status='candidate' if ok else 'review_alignment',
                        score='',x='',y='')
            if valid.any():
                idx=np.nanargmax(scores)
                top=np.sort(scores[valid])[-int(np.ceil(valid.sum()*.01)):]
                result.update(score=round(float(top.mean()),5),x=xy[idx,0],y=xy[idx,1])
            grid=np.zeros((37,37),np.float32)
            grid[xy[valid,1]//14,xy[valid,0]//14]=scores[valid]
            heat=cv2.resize(grid,(518,518))
            alpha=(np.clip((heat-.1)/.45,0,1)*200*m).astype('uint8')
            overlay=canvas.copy()
            overlay.paste((255,40,0),(0,0,518,518),Image.fromarray(alpha))
            if valid.any():
                from PIL import ImageDraw
                x,y=xy[idx]
                ImageDraw.Draw(overlay).ellipse((x-10,y-10,x+10,y+10),outline='yellow',width=2)
            overlay.save(output/name)
            rows.append(result)
            print(name,result['status'],flush=True)
    with (output/'spatial.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('images','masks','pairs','output'):
        p.add_argument(key,type=Path)
    p.add_argument('--model',default='facebook/dinov2-small')
    p.add_argument('--offline',action='store_true')
    a=p.parse_args()
    run(a.images,a.masks,a.pairs,a.output,encoder(a.model,a.offline))
