"""V6.0 grouped out-of-fold evaluation on V5.9 synthetic probes."""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from adapter_features import W,H,P
from tile_maps import mask518
from candidate_union import ranked,hit_rank,read

SIDE=518


def folds(rows,seed=600):
    parents=sorted({r['parent'] for r in rows})
    if len(parents)<5 or len({r['image'] for r in rows})!=len(rows):
        raise ValueError('Need >=5 sources and unique cases')
    rng=np.random.default_rng(seed)
    rng.shuffle(parents)
    return {p:i%5 for i,p in enumerate(parents)}


class PatchHead(nn.Module):
    def __init__(self,frozen,rank=4):
        super().__init__()
        for k in ('weight','bias','scale'):
            self.register_buffer(k,torch.as_tensor(frozen[k]).float())
        self.head=nn.Linear(384,1)
        self.rank=rank
        if rank:
            self.down=nn.Linear(1536,rank,bias=False)
            self.up=nn.Linear(rank,384,bias=False)
            nn.init.zeros_(self.up.weight)

    def forward(self,x,y):
        if self.rank:
            y=y+self.scale*self.up(self.down(x))
        return self.head(F.layer_norm(y,(384,),self.weight,self.bias,1e-6)).squeeze(-1)


def load(folder,name):
    with np.load(folder/(name+'.npz'),allow_pickle=False) as z:
        return torch.from_numpy(z['x']).float(),torch.from_numpy(z['y']).float(),z['valid']


def target_indices(valid,target,rng):
    # Select the token covering the most changed pixels and unchanged controls.
    dims=tuple(round(W*d/max(target.size)) for d in target.size)
    m=Image.new('L',(W,H))
    m.paste(target.resize(dims,Image.Resampling.BOX),((W-dims[0])//2,(H-dims[1])//2))
    counts=np.asarray(m).reshape(H//P,P,W//P,P).sum((1,3))[valid]
    if not counts.any():
        raise ValueError('No covered patch')
    idx=int(counts.argmax())
    coords=np.argwhere(valid)
    pool=np.flatnonzero((counts==0)&(np.max(abs(coords-coords[idx]),axis=1)>=2))
    return idx,rng.choice(pool,size=8,replace=False)


def samples(rows,cache,cases):
    rng=np.random.default_rng(601)
    originals={}
    X,Y=[],[]
    for r in rows:
        name=r['parent']
        if name not in originals:
            originals[name]=load(cache,name)
        a,b,v=originals[name]
        x,y,m=load(cache,r['image'])
        if not np.array_equal(v,m):
            raise ValueError('Mask changed')
        with Image.open(cases/'targets'/r['image']) as target:
            pos,neg=target_indices(m,target,rng)
        for bank,t,orig in [(X,x,a),(Y,y,b)]:
            bank.append(torch.cat([t[pos:pos+1],orig[pos:pos+1],t[neg]]))
    return torch.stack(X),torch.stack(Y)


def loss(logits):
    pos,control,other=logits[:,0],logits[:,1],logits[:,2:]
    return (F.softplus(-pos).mean()+.5*F.softplus(control).mean()
            +.5*F.softplus(other).mean()+.5*F.softplus(control-pos).mean())


def fit(x,y,indices,frozen,rank,epochs=10):
    torch.manual_seed(602)
    model=PatchHead(frozen,rank)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    rng=np.random.default_rng(603)
    history=[]
    for _ in range(epochs):
        order=rng.permutation(indices)
        total=0.
        for start in range(0,len(order),40):
            ids=order[start:start+40]
            opt.zero_grad(set_to_none=True)
            value=loss(model(x[ids],y[ids]))
            if not torch.isfinite(value):
                raise ValueError('Nonfinite loss')
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total+=value.item()*len(ids)
        history.append(total/len(order))
    return model.eval(),history


@torch.no_grad()
def predict(model,features):
    x,y,valid=features
    p=model(x,y).sigmoid().numpy()
    grid=np.zeros_like(valid,dtype=np.float32)
    grid[valid]=p
    pad=(W-H)//(2*P)
    def resize(a):
        return cv2.resize(np.pad(a,((pad,pad),(0,0))),(SIDE,SIDE))
    support=resize(valid.astype(np.float32))
    return resize(grid)/np.maximum(support,1e-6),support>=.5


def boxes(model,features,mask):
    h,s=predict(model,features)
    return ranked(h,s&mask,'adapter'),h


def encode(pts):
    return ' '.join(f'{x},{y}' for x,y,_,_ in pts)


def train(cases,cache,masks,out):
    rows=read(cases/'cases.csv')
    groups=folds(rows)
    out.mkdir(parents=True,exist_ok=False)
    with np.load(cache/'frozen.npz') as z:
        frozen=dict(z)
    x,y=samples(rows,cache,cases)
    with (out/'groups.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['parent','held_out_fold'])
        w.writerows(sorted(groups.items()))
    with (out/'results.csv').open('w',newline='') as f,(out/'loss.csv').open('w',newline='') as log:
        w=csv.writer(f)
        w.writerow('image parent kind zone radius strength fold method before_rank after_rank before_count after_count before_pts after_pts'.split())
        logger=csv.writer(log)
        logger.writerow(['method','fold','epoch','loss'])
        for fold in range(5):
            train_ids=[i for i,r in enumerate(rows) if groups[r['parent']]!=fold]
            held=[r for r in rows if groups[r['parent']]==fold]
            models={}
            for method,rank in [('linear',0),('lora',4)]:
                model,history=fit(x,y,train_ids,frozen,rank)
                models[method]=model
                save_file(model.state_dict(),str(out/f'{method}_{fold}.safetensors'))
                logger.writerows((method,fold,j+1,v) for j,v in enumerate(history))
            before={}
            for r in held:
                parent=r['parent']
                if parent not in before:
                    mask=mask518(masks/parent)
                    original=load(cache,parent)
                    before[parent]=(mask,{k:boxes(m,original,mask)[0] for k,m in models.items()})
                mask,origin=before[parent]
                sample=load(cache,r['image'])
                for k,m in models.items():
                    p=origin[k]
                    q,_=boxes(m,sample,mask)
                    hit=[hit_rank(v,int(r['x518']),int(r['y518'])) for v in (p,q)]
                    w.writerow([r[t] for t in ('image','parent','kind','zone','radius','strength')]+
                               [fold,k,*hit,len(p),len(q),encode(p),encode(q)])
            f.flush()
            print('held-out fold',fold,len(held),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cases','cache','masks','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    train(a.cases,a.cache,a.masks,a.out)
