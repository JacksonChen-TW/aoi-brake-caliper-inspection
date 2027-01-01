"""DINOv2 depth ablation using V6.0 grouped probes."""
from pathlib import Path
import sys
import csv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from adapter_features import backbone, frame

LAYERS = (4, 8, 12)


@torch.no_grad()
def extract(net, image, mask):
    with Image.open(image) as im, Image.open(mask) as m:
        canvas, valid = frame(im.convert('RGB'), m.convert('L'))
    x = torch.from_numpy(np.array(canvas)).float()/255
    x = (x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
    states = net(pixel_values=x.permute(2,0,1)[None],output_hidden_states=True).hidden_states
    features = torch.stack([states[i][0,1:][valid.ravel()] for i in LAYERS],1)
    return features.half().numpy(), valid


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def cache(root, probes, model, folder):
    net = backbone(model)
    folder.mkdir(exist_ok=True)
    rows = read(probes/'cases.csv')
    for names,src,sub in [(sorted({r['parent'] for r in rows}),root,'crops'),
                          ([r['image'] for r in rows],probes,'images')]:
        for n in names:
            dest = folder/(n+'.npz')
            if dest.exists():
                continue
            f,v = extract(net,src/sub/n,src/'masks'/n)
            np.savez(dest,f=f,v=v)
            print(n,flush=True)


VARIANTS = {'L12':(2,), 'L4':(0,), 'L8':(1,), 'L4_8_12':(0,1,2)}


class Probe(nn.Module):
    def __init__(self, variant, weight, bias):
        super().__init__()
        self.indices = VARIANTS[variant]
        self.register_buffer('weight', weight.detach().clone())
        self.register_buffer('bias', bias.detach().clone())
        self.head = nn.Linear(384*len(self.indices),1)

    def forward(self, x, unused=None):
        z = F.layer_norm(x[...,list(self.indices),:],(384,),self.weight,self.bias,1e-6)
        return self.head(z.flatten(-2)).squeeze(-1)


def fit(samples, indices, variant, norm):
    from adapter_train import loss
    torch.manual_seed(602)
    model = Probe(variant,norm.weight,norm.bias)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    rng = np.random.default_rng(603)
    history = []
    for epoch in range(10):
        total = 0.
        order = rng.permutation(indices)
        for offset in range(0,len(order),40):
            ids = order[offset:offset+40]
            optimizer.zero_grad(set_to_none=True)
            value = loss(model(samples[ids]))
            if not torch.isfinite(value):
                raise ValueError('Nonfinite loss')
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            total += value.item()*len(ids)
        history.append(total/len(indices))
    return model.eval(),history


def load(folder,name):
    with np.load(folder/(name+'.npz'),allow_pickle=False) as d:
        return torch.from_numpy(d['f']).float(),None,d['v']


def training_set(rows, folder, probes):
    from adapter_train import target_indices
    rng = np.random.default_rng(601)
    data = []
    for r in rows:
        a,_,v = load(folder,r['parent'])
        b,_,m = load(folder,r['image'])
        if not np.array_equal(v,m):
            raise ValueError('Foreground mismatch')
        with Image.open(probes/'targets'/r['image']) as t:
            pos,neg = target_indices(v,t,rng)
        data.append(torch.cat([b[pos:pos+1],a[pos:pos+1],b[neg]]))
    return torch.stack(data)


def write(path, rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def train(root, probes, model, folder, baseline, output):
    from adapter_train import folds, boxes, mask518, encode, hit_rank
    from safetensors.torch import save_file
    rows = read(probes/'cases.csv')
    groups = folds(rows)
    old = read(baseline)
    if len(old)!=2*len(rows) or {(r['image'],r['method']) for r in old}!={
            (r['image'],m) for r in rows for m in ('linear','lora')}:
        raise ValueError('Missing or duplicate baseline')
    cases = {r['image']:r for r in rows}
    for r in old:
        if groups[r['parent']]!=int(r['fold']) or any(
                r[k]!=cases[r['image']][k] for k in ('parent','kind','zone','x518','y518')):
            raise ValueError('Baseline mismatch')
    samples = training_set(rows,folder,probes)
    norm = backbone(model).layernorm
    output.mkdir(exist_ok=False)
    logs = []
    for fold in range(5):
        indices = [i for i,r in enumerate(rows) if groups[r['parent']]!=fold]
        models = {}
        for variant in VARIANTS:
            head,history = fit(samples,indices,variant,norm)
            models[variant] = head
            save_file(head.state_dict(),str(output/f'{variant}-{fold}.safetensors'),
                      metadata={'variant':variant,'fold':str(fold)})
            logs.extend(dict(fold=fold,method=variant,epoch=i+1,loss=v) for i,v in enumerate(history))
        parents = {}
        for r in rows:
            p = r['parent']
            if groups[p]!=fold:
                continue
            if p not in parents:
                mask = mask518(root/'masks'/p)
                original = load(folder,p)
                parents[p] = mask,{k:boxes(h,original,mask)[0] for k,h in models.items()}
            mask, before = parents[p]
            altered = load(folder,r['image'])
            for k,h in models.items():
                item = {key:r[key] for key in ('image','parent','kind','zone','radius','strength','x518','y518')}
                item.update(fold=fold,method=k)
                for tag,pts in [('before',before[k]),('after',boxes(h,altered,mask)[0])]:
                    item[tag+'_rank'] = hit_rank(pts,int(r['x518']),int(r['y518']))
                    item[tag+'_count'] = len(pts)
                    item[tag+'_pts'] = encode(pts)
                old.append(item)
        print('fold',fold,flush=True)
    write(output/'results.csv',old)
    write(output/'loss.csv',logs)


def predict(model, checkpoint, image, mask):
    from adapter_train import boxes, mask518, encode
    from safetensors import safe_open
    from safetensors.torch import load_file
    with safe_open(str(checkpoint),framework='pt') as f:
        variant = f.metadata()['variant']
    state = load_file(str(checkpoint))
    head = Probe(variant,state['weight'],state['bias'])
    head.load_state_dict(state)
    features,valid = extract(backbone(model),image,mask)
    return encode(boxes(head.eval(),(torch.from_numpy(features).float(),None,valid),mask518(mask))[0])


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    for fn,args in [(cache,'root probes model folder'),(train,'root probes model folder baseline output'),
                    (predict,'model checkpoint image mask')]:
        sub = actions.add_parser(fn.__name__)
        for key in args.split():
            sub.add_argument(key,type=Path)
        sub.set_defaults(func=fn)
    args = vars(parser.parse_args())
    result = args.pop('func')(**args)
    if result is not None:
        print(result)
