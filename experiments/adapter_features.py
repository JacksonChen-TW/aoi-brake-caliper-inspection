"""Cache frozen DINOv2 tensors for optional LoRA on the final MLP projection."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from PIL import Image

W,H,P=392,280,14


def frame(image,mask):
    if image.size!=mask.size:
        raise ValueError('Mask dimensions differ')
    scale=W/max(image.size)
    dims=tuple(round(scale*d) for d in image.size)
    if dims[1]>H:
        raise ValueError('Expected landscape caliper crop')
    off=((W-dims[0])//2,(H-dims[1])//2)
    m=Image.new('L',(W,H))
    m.paste(mask.resize(dims,Image.Resampling.NEAREST),off)
    canvas=Image.new('RGB',(W,H),(124,116,104))
    canvas.paste(image.resize(dims,Image.Resampling.BICUBIC),off,m.crop((*off,off[0]+dims[0],off[1]+dims[1])))
    valid=np.asarray(m.resize((W//P,H//P),Image.Resampling.BOX))>=153
    if not valid.any():
        raise ValueError('No foreground')
    return canvas,valid


def backbone(model):
    from transformers import Dinov2Model
    net=Dinov2Model.from_pretrained(str(model),local_files_only=True,use_safetensors=True).eval()
    if (net.config.hidden_size,net.config.patch_size,net.config.num_hidden_layers)!=(384,14,12):
        raise ValueError('Expected DINOv2-small')
    return net.requires_grad_(False)


@torch.no_grad()
def features(net,image,mask):
    canvas,valid=frame(image,mask)
    x=torch.from_numpy(np.array(canvas)).float()/255
    x=(x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
    saved=[]
    layer=net.encoder.layer[-1]
    hook=layer.mlp.fc2.register_forward_pre_hook(lambda mod,inp:saved.append(inp[0]))
    try:
        out=net(pixel_values=x.permute(2,0,1)[None],output_hidden_states=True)
    finally:
        hook.remove()
    residual=out.hidden_states[-1]
    torch.testing.assert_close(net.layernorm(residual),out.last_hidden_state)
    return dict(x=saved[0][0,1:][valid.ravel()].half().numpy(),
                y=residual[0,1:][valid.ravel()].half().numpy(),valid=valid)


def build(cases,crops,masks,model,out):
    net=backbone(model)
    out.mkdir(parents=True,exist_ok=False)
    with (cases/'cases.csv').open() as f:
        rows=list(csv.DictReader(f))
    layer=net.encoder.layer[-1]
    np.savez(out/'frozen.npz',scale=layer.layer_scale2.lambda1.numpy(),
             weight=net.layernorm.weight.numpy(),bias=net.layernorm.bias.numpy())
    for name in sorted({r['parent'] for r in rows})+[r['image'] for r in rows]:
        source=crops if (crops/name).is_file() else cases/'images'
        if (crops/name).exists() and (cases/'images'/name).exists():
            raise ValueError('Conflicting names')
        folder=masks if source==crops else cases/'masks'
        d=features(net,Image.open(source/name).convert('RGB'),Image.open(folder/name).convert('L'))
        np.savez(out/(name+'.npz'),**d)
        print(name,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cases','crops','masks','model','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    build(a.cases,a.crops,a.masks,a.model,a.out)
