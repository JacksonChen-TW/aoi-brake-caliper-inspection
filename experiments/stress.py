"""V4.6 paired synthetic stress sweep, one frozen V4.5 head and bank."""
import argparse
import sys
from pathlib import Path

from crosslight import LIGHTS, METHODS, triplet, distances, encoder, write, Image, np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from aoi.synthetic import synthetic_caliper

LEVELS = dict(glare=(80,180,300), shadow=(.35,.65,.9),
              scratch=(5,3,1), shift=(5,10,15))


# Training uses distinct shadow strengths from every evaluation condition.
TRAIN_SHADOWS = (.25, .50, .78, .95)


def render(seed, ng, factor, level):
    y,x = np.indices((64,64))
    rgb = np.array(synthetic_caliper(seed=seed, defect=ng and factor!='scratch'),float)
    if ng and factor=='scratch':
        rgb[27:38,50-level//2:51+level//2] += 65
    spot = (x-50)**2+(y-32)**2
    if factor=='shadow_scratch' and ng:
        rgb = np.array(synthetic_caliper(seed=seed, defect=False),float)
        rgb[27:38,50] += 65
    if factor=='offset_shadow':
        rgb *= (1-level*np.exp(-((x-45)**2+(y-36)**2)/100))[...,None]
    if factor in ('shadow','shadow_scratch'):
        rgb *= (1-level*np.exp(-spot/100))[...,None]
    for light,cx in zip(LIGHTS,(50,15,34)):
        if factor=='shift':
            cx += level
        glare = 245*np.exp(-((x-cx)**2+(y-32)**2)/55)
        if factor=='glare':
            glare += level*np.exp(-spot/65)
        yield light, np.clip(rgb+glare[...,None],0,255).astype('uint8')


def sweep(output, extract, cutoff=.2, pairs=4, augment=False):
    from learned_light import fit, pack
    if not 0 < cutoff <= 2 or pairs < 1:
        raise ValueError('Invalid cutoff or pair count')
    output.mkdir(parents=True,exist_ok=False)
    methods = METHODS + ('learned',)
    conditions = dict(base=(0,), **LEVELS)
    if augment:
        methods += ('shadow_bank',)
        conditions.update(offset_shadow=(.35,.65,.9), shadow_scratch=(.35,.65,.9))
    banks = {m:[] for m in methods}
    samples, cases, summary = [], [], []

    def encode(folder, seed, ng, factor, level):
        folder.mkdir(parents=True)
        for light, rgb in render(seed,ng,factor,level):
            Image.fromarray(rgb).save(folder/(light+'.png'))
        tokens,q,missing = triplet(folder,folder/'preview',extract,224)
        return tokens,pack(np.stack([tokens[n] for n in LIGHTS]),q),missing

    for i in range(2):
        tokens,pair,_ = encode(output/f'train{i}',i,False,'base',0)
        samples.append(pair)
        for m in METHODS:
            banks[m].append(tokens[m])
    head = fit(samples,output)
    banks['learned'] = [head(*s).detach().numpy() for s in samples]
    if augment:
        banks['shadow_bank'] = banks['learned'].copy()
        for i in range(2):
            for strength in TRAIN_SHADOWS:
                _, sample, _ = encode(output/f'aug{i}_{strength}',i,False,'shadow',strength)
                banks['shadow_bank'].append(head(*sample).detach().numpy())
    for factor,levels in conditions.items():
        for level in levels:
            rows=[]
            for seed in range(2,2+pairs):
                for ng in (False,True):
                    key=f'{factor}_{level}/{seed}_{int(ng)}'
                    row=dict(factor=factor,level=level,seed=seed,ng=int(ng),folder=key,
                             retake=0,unresolved=0,**dict.fromkeys(methods))
                    try:
                        tokens,sample,missing=encode(output/key,seed,ng,factor,level)
                    except ValueError as exc:
                        if 'full patch lacks exposure' not in str(exc):
                            raise
                        row.update(retake=1,unresolved=None)
                    else:
                        row['unresolved']=missing
                        tokens['learned']=head(*sample).detach().numpy()
                        if augment:
                            tokens['shadow_bank'] = tokens['learned']
                        for m in methods:
                            d=distances(tokens[m],banks[m])
                            row[m]=float(np.sort(d)[-((len(d)+99)//100):].mean())
                    rows.append(row)
            cases.extend(rows)
            for m in methods:
                ok,ng=([r[m] for r in rows if r['ng']==v and not r['retake']] for v in (0,1))
                summary.append(dict(factor=factor,level=level,method=m,cutoff=cutoff,
                                    ok_scored=len(ok),ok_flagged=sum(x>=cutoff for x in ok),
                                    ng_scored=len(ng),ng_missed=sum(x<cutoff for x in ng),
                                    retakes=len(rows)-len(ok)-len(ng)))
            print(factor,level,flush=True)
    write(output/'summary.csv',summary)
    write(output/'cases.csv',cases)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--model',default='facebook/dinov2-small')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--cutoff',type=float,default=.2)
    p.add_argument('--pairs',type=int,default=4)
    p.add_argument('--augment',action='store_true',help='V4.7 shadow bank and transfer checks')
    a=p.parse_args()
    sweep(a.output,encoder(a.model,a.offline),a.cutoff,a.pairs,a.augment)
