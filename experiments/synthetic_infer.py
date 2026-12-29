"""Infer matched whole and tiled maps for V5.8 with fixed reference geometry."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from spatial import describe,encoder,register
from fusion import field
from tile_bank import extract_tiles
from tile_maps import score,load
from dual_branch import read


def infer(cases,images,masks,ref_tiles,out,extract):
    out.mkdir(parents=True,exist_ok=False)
    refs={}
    for row in read(cases/'cases.csv'):
        name,ref=row['image'],row['reference']
        if ref not in refs:
            refs[ref]=(describe(images,masks,ref,extract),load(ref_tiles/(ref+'.npz')))
        reference,bank=refs[ref]
        q=describe(cases/'images',cases/'masks',name,extract)
        matrix,_,iou=register(q[0],reference[0])
        h,support,coverage=field(q,reference,matrix)
        keep=support & q[0]
        tiles=extract_tiles(Image.open(cases/'images'/name).convert('RGB'),
                            Image.open(cases/'masks'/name).convert('L'),extract)
        tiled,tmask,tc=score(tiles,bank,matrix,q[0])
        if iou<.75 or min(tc,coverage)<.9 or not keep.any():
            raise ValueError('Check reference match for '+name)
        np.savez_compressed(out/(name+'.npz'),L12=np.where(keep,h,0),
                            keep=keep,heat=tiled,tmask=tmask)
        print(name,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cases','images','masks','ref_tiles','out','model'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    infer(a.cases,a.images,a.masks,a.ref_tiles,a.out,encoder(str(a.model),True))
