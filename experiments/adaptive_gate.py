"""V5.5 spatial gate on frozen V5.3 maps. No training or QC decisions."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from dual_branch import normalize, peaks, read
from layer_metrics import point, percentile


def canvas(path):
    im = Image.open(path).convert('RGB')
    dims = tuple(round(518*d/max(im.size)) for d in im.size)
    out = Image.new('RGB',(518,518))
    out.paste(im.resize(dims),tuple((518-d)//2 for d in dims))
    return np.asarray(out)


def gate(rgb,mask,a,b):
    # Texture and near-white highlight proxies use only matched foreground.
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
    def smooth(t):
        return cv2.GaussianBlur(t.astype(np.float32),(0,0),6)
    support = np.maximum(smooth(mask),1e-6)
    def avg(t):
        return smooth(t*mask)/support
    texture = np.clip(np.sqrt(np.maximum(avg(gray**2)-avg(gray)**2,0))/35,0,1)
    glare = np.clip(avg(np.clip((gray-200)/45,0,1))*3,0,1)
    u,v = normalize(a,mask),normalize(b,mask)
    agreement = np.exp(-np.abs(u-v))
    weight = np.clip(.55+.25*texture-.35*glare+.15*(agreement-.5),.2,.9)
    weight = np.where(mask,avg(weight),0)
    return weight*u+(1-weight)*v,weight


def process(folder,images,name):
    rgb = canvas(images/name)
    with np.load(folder/(name+'.npz'),allow_pickle=False) as z:
        mask = z['keep']
        h,w = gate(rgb,mask,z['L12'],z['attention'])
        if not np.isfinite(h).all() or h.max()<=0:
            raise ValueError('No usable peak for '+name)
        return mask,h,w,z['L12']


def run(original,images,modified,probe,output,vertical=False):
    groups = {}
    for r in read(probe/'probes.csv'):
        groups.setdefault(r['parent'],{})[r['kind']] = r
    rows = [r for r in read(original/'scores.csv') if r['method']=='L12']
    if not rows or not groups.keys() <= {r['image'] for r in rows}:
        raise ValueError('Check original and probe manifests')
    with output.open('x',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('image reference hold method peak_x peak_y shift_from_L12 light_shift light_pct line_pct gain top1 top3 weight10 weight50 weight90'.split())
        for row in rows:
            name = row['image']
            mask,h,w,base = process(original,images,name)
            metrics = ['']*6
            if name in groups:
                pair = groups[name]
                r,t = pair['light'],pair['line']
                if any(r[k]!=t[k] for k in ('x','y','reference','hold')) or any(
                        r[k]!=row[k] for k in ('reference','hold')):
                    raise ValueError('Unpaired probes')
                m1,a,_,_ = process(modified,probe/'images',r['image'])
                m2,b,_,_ = process(modified,probe/'images',t['image'])
                if not np.array_equal(mask,m1) or not np.array_equal(mask,m2):
                    raise ValueError('Inconsistent support')
                x,y = int(r['x']),int(r['y'])
                p,q = [percentile(v.T,mask.T,y,x) if vertical else
                       percentile(v,mask,x,y) for v in (a,b)]
                hits = [max(abs(i-x),abs(j-y))<=36 for i,j in peaks(b,mask)]
                metrics = [np.linalg.norm(point(h)-point(a))/518,p,q,q-p,
                           int(any(hits[:1])),int(any(hits))]
            writer.writerow([name,row['reference'],row['hold'],'adaptive_gate',
                             *point(h)[::-1],np.linalg.norm(point(h)-point(base))/518,
                             *metrics,*np.percentile(w[mask],[10,50,90])])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('original','images','modified','probe','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--vertical',action='store_true')
    args=parser.parse_args()
    run(args.original,args.images,args.modified,args.probe,args.output,args.vertical)
