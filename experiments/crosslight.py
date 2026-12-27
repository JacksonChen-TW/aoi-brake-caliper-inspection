"""V4.4 fixed cross-attention across registered lighting conditions."""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

from dino import features, distances, encoder, np, Image
from fewshot import auc, write
from lighting import process, LIGHTS

METHODS = (*LIGHTS, 'brightness', 'attention')


def attend(stack, coverage):
    # Query the other two exposures at the same location using each light.
    logits = np.einsum('ipd,jpd->pij', stack, stack) / .1
    logits[:, np.arange(3), np.arange(3)] = -np.inf
    logits += np.log(np.maximum(coverage.T[:,None,:], 1e-8))
    weights = np.exp(logits - logits.max(-1, keepdims=True))
    weights *= coverage.T[:,None,:] > 0
    weights /= np.maximum(weights.sum(-1, keepdims=True), 1e-12)
    mixed = np.einsum('pij,jpd->ipd', weights, stack)
    result = ((stack + mixed) * coverage[...,None]).sum(0)
    norm = np.linalg.norm(result, axis=1, keepdims=True)
    if (norm < 1e-8).any():
        raise ValueError('No reliable feature at one or more locations')
    return result / norm


def triplet(folder, dest, extract, size):
    info = process(folder, dest)
    tokens, quality = [], []
    for light in LIGHTS:
        t, valid, box, image = features(folder/(light+'.png'), extract, size)
        rgb = np.asarray(image)
        good = (rgb.mean(-1)>8) & (rgb.max(-1)<250)
        mask = Image.new('F',(size,size))
        mask.paste(Image.fromarray(good.astype('float32')).resize(
            (box[2]-box[0],box[3]-box[1]),Image.Resampling.BOX),box)
        grid = np.asarray(mask).reshape(size//14,14,size//14,14).mean((1,3))
        quality.append(grid[valid])
        tokens.append(t)
    q = np.stack(quality)
    if not q.max(0).all():
        raise ValueError('A full patch lacks exposure; inspect review.png and retake')
    tokens.append(features(dest/'fused.png',extract,size)[0])
    tokens.append(attend(np.stack(tokens[:3]),q))
    return dict(zip(METHODS,tokens)), q, info['unresolved']


def study(root, output, extract, cutoff, size=518, learn=False):
    if not 0 < cutoff <= 2 or size < 14 or size%14:
        raise ValueError('Check cutoff or input size')
    with (root/'lights.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    seen, hashes = set(), set()
    for row in rows:
        pid=row['part_id'].strip()
        if not pid or pid in seen or (row['split'],row['qc']) not in {
                ('train','OK'),('val','NG'),('val','OK')}:
            raise ValueError('Use one row per unique part, train OK and val OK/NG only')
        seen.add(pid)
        for name in LIGHTS:
            path=root/row['folder']/(name+'.png')
            digest=hashlib.sha256(path.read_bytes()).digest()
            if digest in hashes:
                raise ValueError(f'Duplicate exposure: {path}')
            hashes.add(digest)
    if {r['qc'] for r in rows if r['split']=='val'} != {'OK','NG'} or not any(
            r['split']=='train' for r in rows):
        raise ValueError('Missing reference or validation class')
    output.mkdir(parents=True,exist_ok=False)
    methods = METHODS + (('learned',) if learn else ())
    if learn:
        from learned_light import fit, pack
    samples, head = [], None
    banks={name:[] for name in methods}
    cases=[]
    for i,row in sorted(enumerate(rows),key=lambda pair:pair[1]['split']):
        tokens, coverage, unresolved=triplet(root/row['folder'],output/str(i),extract,size)
        if learn:
            sample = pack(np.stack([tokens[n] for n in LIGHTS]), coverage)
            if row['split']=='train':
                samples.append(sample)
            else:
                if head is None:
                    head = fit(samples, output)
                    banks['learned'] = [head(*pair).detach().numpy() for pair in samples]
                    samples.clear()
                tokens['learned'] = head(*sample).detach().numpy()
        if row['split']=='train':
            for name in METHODS:
                banks[name].append(tokens[name])
            continue
        case=dict(part_id=row['part_id'],qc=row['qc'],preview=i,unresolved=unresolved)
        for name,t in tokens.items():
            d=distances(t,banks[name])
            case[name]=float(np.sort(d)[-((len(d)+99)//100):].mean())
        case['lost_vs_any_light']=int(row['qc']=='NG' and case['attention']<cutoff
                                      and max(case[n] for n in LIGHTS)>=cutoff)
        if learn:
            case['lost_vs_fixed'] = int(row['qc']=='NG' and case['learned'] < cutoff <= case['attention'])
            case['lost_learned_vs_any_light'] = int(row['qc']=='NG' and case['learned'] < cutoff
                                                   <= max(case[n] for n in LIGHTS))
        cases.append(case)
    report=[]
    for name in methods:
        ok,ng=([c[name] for c in cases if c['qc']==label] for label in ('OK','NG'))
        report.append(dict(method=name,cutoff=cutoff,ok=len(ok),ng=len(ng),
                           ok_flagged=sum(v>=cutoff for v in ok),
                           ng_missed=sum(v<cutoff for v in ng),auc=auc(ok,ng)))
    write(output/'parts.csv',cases)
    write(output/'summary.csv',report)
    return report


def demo(root):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    from aoi.synthetic import synthetic_caliper
    root.mkdir(parents=True,exist_ok=False)
    rows=[]
    y,x=np.indices((64,64))
    for i in range(10):
        folder=root/str(i)
        folder.mkdir()
        rgb=np.array(synthetic_caliper(seed=i,defect=i>=6),dtype=float)
        for light,cx in zip(LIGHTS,[50,15,34]):
            glare=245*np.exp(-((x-cx)**2+(y-32)**2)/55)
            frame=np.clip(rgb+glare[...,None],0,255).astype('uint8')
            Image.fromarray(frame).save(folder/(light+'.png'))
        rows.append(dict(part_id=i,folder=i,split='train' if i<2 else 'val',
                         qc='NG' if i>=6 else 'OK'))
    write(root/'lights.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--learn',action='store_true')
    p.add_argument('--demo',action='store_true')
    p.add_argument('--cutoff',type=float,required=True)
    p.add_argument('--size',type=int,default=518)
    p.add_argument('--model',default='facebook/dinov2-small')
    p.add_argument('--offline',action='store_true')
    a=p.parse_args()
    if a.demo:
        demo(a.root)
    print(study(a.root,a.output,encoder(a.model,a.offline),a.cutoff,a.size,a.learn))
