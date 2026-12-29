"""V5.9 balanced sub-study: four cases per source, fixed before scoring."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from tile_maps import load,score,mask518
from tile_bank import extract_tiles
from spatial import encoder,register
from synthetic_defects import TYPES
from dual_branch import read


def subset(rows):
    images = list(dict.fromkeys(r['parent'] for r in rows))
    chosen=[]
    for r in rows:
        # Rotate the class assigned to each radius/contrast cell across sources.
        cell=2*int(r['radius']=='24')+int(r['strength']=='50')
        if TYPES.index(r['kind'])==(images.index(r['parent'])+cell)%len(TYPES):
            chosen.append(r)
    return chosen


def infer(cases,masks,bank,out,extract):
    out.mkdir(exist_ok=False,parents=True)
    refs={}
    for r in subset(read(cases/'cases.csv')):
        n,ref=r['image'],r['reference']
        if ref not in refs:
            refs[ref]=(load(bank/(ref+'.npz')),mask518(masks/ref))
        refdata,rm=refs[ref]
        qm=mask518(masks/r['parent'])
        matrix,_,iou=register(qm,rm)
        q=extract_tiles(Image.open(cases/'images'/n).convert('RGB'),
                        Image.open(cases/'masks'/n).convert('L'),extract)
        heat,keep,cov=score(q,refdata,matrix,qm)
        if iou<.75 or cov<.9:
            raise ValueError('Poor alignment '+n)
        np.savez_compressed(out/(n+'.npz'),heat=heat,keep=keep)
        print(n,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cases','masks','bank','out','model'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    infer(a.cases,a.masks,a.bank,a.out,encoder(str(a.model),True))
