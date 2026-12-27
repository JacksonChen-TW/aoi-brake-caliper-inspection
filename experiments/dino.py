"""V4.1: frozen DINOv2 patch retrieval on the V3 manifest."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def encoder(source, offline):
    import torch
    from transformers import Dinov2Model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = Dinov2Model.from_pretrained(source, local_files_only=offline,
                                        use_safetensors=True).eval().to(device)
    if model.config.patch_size != 14:
        raise ValueError('Expected a 14-pixel backbone')

    @torch.inference_mode()
    def extract(image):
        rgb = np.asarray(image, dtype=np.float32) / 255
        x = (rgb - np.array([.485,.456,.406], dtype=np.float32)) / np.array(
            [.229,.224,.225], dtype=np.float32)
        tensor = torch.from_numpy(x).permute(2,0,1).unsqueeze(0).to(device)
        return model(pixel_values=tensor).last_hidden_state[0,1:].cpu().numpy()
    return extract


def features(path, extract, size):
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert('RGB')
    # Preserve the complete field of view and exclude padded patch centres.
    w, h = im.size
    scale = size/max(w,h)
    sw, sh = max(1,round(w*scale)), max(1,round(h*scale))
    x, y = (size-sw)//2, (size-sh)//2
    canvas = Image.new('RGB',(size,size),(124,116,104))
    canvas.paste(im.resize((sw,sh),Image.Resampling.BICUBIC),(x,y))
    c = np.arange(7,size,14)
    valid = np.outer((c>=y)&(c<y+sh), (c>=x)&(c<x+sw))
    tokens = np.asarray(extract(canvas), dtype=np.float32)
    if tokens.ndim != 2 or len(tokens) != valid.size or not valid.any():
        raise ValueError(f'Invalid patch grid for {path}')
    tokens = tokens[valid.ravel()]
    norms = np.linalg.norm(tokens,axis=1,keepdims=True)
    if not np.isfinite(norms).all() or (norms<=0).any():
        raise ValueError(f'Invalid features for {path}')
    return tokens/norms, valid, (x,y,x+sw,y+sh), im


def distances(query, bank):
    best = np.full(len(query), -1., dtype=np.float32)
    for reference in bank:
        for i in range(0,len(reference),1024):
            best = np.maximum(best, (query @ reference[i:i+1024].T).max(axis=1))
    return np.clip(1-best,0,2)


def run(manifest, output, extract, size=518):
    if size < 14 or size % 14:
        raise ValueError('size must be a positive multiple of 14')
    with manifest.open(encoding='utf-8-sig',newline='') as stream:
        rows = list(csv.DictReader(stream))
    parts, seen, digests, banks = {}, set(), set(), {}
    for r in rows:
        pid, view, split, qc = (r[k] for k in ('part_id','view','split','qc'))
        if (not pid.strip() or pid != pid.strip() or not view.strip() or view != view.strip()
                or split not in ('train','val','test') or qc not in ('OK','NG')
                or r['usable'] not in ('0','1')):
            raise ValueError('Invalid manifest row')
        if parts.setdefault(pid,(split,qc)) != (split,qc) or (pid,view) in seen:
            raise ValueError(f'Conflicting part or repeated view: {pid}')
        seen.add((pid,view))
        if r['usable']=='0':
            continue
        path = manifest.parent/r['image']
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in digests:
            raise ValueError(f'Duplicate image: {path}')
        digests.add(digest)
        if split=='train' and qc=='OK':
            banks.setdefault(view,[]).append(features(path,extract,size)[0])
    if not banks or not any(r['split']!='train' for r in rows):
        raise ValueError('Need usable OK train references and evaluation rows')
    output.mkdir(parents=True,exist_ok=False)
    fields = 'part_id view split qc image usable status references dinov2 heatmap'
    with (output/'scores.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields.split(),extrasaction='ignore')
        writer.writeheader()
        for i,r in enumerate(rows):
            if r['split']=='train':
                continue
            bank = banks.get(r['view'],[])
            r.update(references=len(bank),dinov2='',heatmap='')
            if not bank or r['usable']=='0':
                r.update(status='missing_reference' if not bank else 'unusable',usable='0')
            else:
                q, valid, box, im = features(manifest.parent/r['image'],extract,size)
                d = distances(q,bank)
                k = math.ceil(.01*len(d))
                grid = np.zeros(valid.shape,dtype=np.float32)
                grid[valid] = d
                np.save(output/f'{i}.npy',np.where(valid,grid,np.nan))
                heat = Image.fromarray(grid).resize((size,size),Image.Resampling.BILINEAR)
                heat = heat.crop(box).resize(im.size,Image.Resampling.BILINEAR)
                # Shared scale: red at cosine distance >= 0.5.
                alpha = Image.fromarray((np.clip(np.asarray(heat)*2,0,1)*190).astype('uint8'))
                im.paste((255,0,0),(0,0,*im.size),alpha)
                im.save(output/f'{i}.png')
                r.update(status='scored',dinov2=float(np.sort(d)[-k:].mean()),heatmap=f'{i}.png')
            writer.writerow(r)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--model',default='facebook/dinov2-small')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--size',type=int,default=518)
    a = p.parse_args()
    run(a.manifest,a.output,encoder(a.model,a.offline),a.size)
