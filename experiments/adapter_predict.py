"""Offline experimental patch ranking for one crop using a V6.0 checkpoint."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from safetensors.torch import load_file

from adapter_features import features,backbone
from adapter_train import PatchHead,boxes,SIDE
from tile_maps import mask518


def restore(path):
    state=load_file(str(path))
    rank=state['down.weight'].shape[0] if 'down.weight' in state else 0
    head=PatchHead(state,rank)
    head.load_state_dict(state,strict=True)
    return head.eval()


def run(model,checkpoint,image,mask,output):
    head=restore(checkpoint)
    net=backbone(model)
    rgb=Image.open(image).convert('RGB')
    feat=features(net,rgb,Image.open(mask).convert('L'))
    tensors=(torch.from_numpy(feat['x']).float(),torch.from_numpy(feat['y']).float(),feat['valid'])
    pts,h=boxes(head,tensors,mask518(mask))
    dims=tuple(round(s*SIDE/max(rgb.size)) for s in rgb.size)
    out=Image.new('RGB',(SIDE,SIDE),(32,49,62))
    out.paste(rgb.resize(dims),tuple((SIDE-d)//2 for d in dims))
    draw=ImageDraw.Draw(out)
    for x,y,_,rank in pts:
        draw.rectangle((x-36,y-36,x+36,y+36),outline='yellow' if rank==1 else 'white',width=2)
        draw.text((max(0,x-32),max(0,y-32)),str(rank),stroke_width=2,stroke_fill='black')
    with output.open('xb') as f:
        out.save(f,format='PNG')
    return [(x,y,float(h[y,x])) for x,y,_,rank in pts]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','checkpoint','image','mask','output'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    print(run(a.model,a.checkpoint,a.image,a.mask,a.output))
