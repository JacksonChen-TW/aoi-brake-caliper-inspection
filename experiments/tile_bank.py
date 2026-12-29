"""V5.6 DINOv2 tile extraction on a 700 x 476 canvas."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from dino import encoder

WIDTH,HEIGHT,TILE,PATCH = 700,476,420,14
STARTS = (0,WIDTH-TILE)


def extract_tiles(image,mask,extract):
    if image.size != mask.size:
        raise ValueError('Image and mask dimensions differ')
    scale = WIDTH/max(image.size)
    w,h = [round(v*scale) for v in image.size]
    if h>HEIGHT or min(w,h)<1:
        raise ValueError('Require landscape crops with height/width <= 0.68')
    offset = ((WIDTH-w)//2,(HEIGHT-h)//2)
    canvas = Image.new('RGB',(WIDTH,HEIGHT),(124,116,104))
    m = Image.new('L',canvas.size)
    small = mask.resize((w,h),Image.Resampling.NEAREST)
    m.paste(small,offset)
    canvas.paste(image.resize((w,h),Image.Resampling.BICUBIC),offset,small)
    grid = np.asarray(m.resize((WIDTH//PATCH,HEIGHT//PATCH),Image.Resampling.BOX))>=153
    if not grid.any():
        raise ValueError('No foreground tokens')
    features = []
    for x in STARTS:
        t = extract(canvas.crop((x,0,x+TILE,HEIGHT)))
        if len(t)!=TILE*HEIGHT//PATCH**2 or not np.isfinite(t).all():
            raise ValueError('Unexpected model output')
        t = t/np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-9)
        features.append(t.reshape(HEIGHT//PATCH,TILE//PATCH,-1))
    return dict(tokens=np.stack(features),grid=grid,mask=np.asarray(m)>127)


def build(images,masks,output,extract):
    output.mkdir(parents=True,exist_ok=False)
    for p in sorted(images.glob('*.png')):
        data = extract_tiles(Image.open(p).convert('RGB'),
                             Image.open(masks/p.name).convert('L'),extract)
        np.savez(output/(p.name+'.npz'),**data)
        print(p.name,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('images','masks','output','model'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    build(a.images,a.masks,a.output,encoder(str(a.model),True))
