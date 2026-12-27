"""Offline V3–V6 classification experiments, separate from detection."""
import argparse
import csv
import sys
import time
from pathlib import Path
from collections import defaultdict
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from aoi.inspection import inspect_part, starts, fuse_pixel


def evaluate(args):
    groups = defaultdict(list)
    with open(args.input, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if not row['part_id'].strip():
                raise ValueError('missing part_id')
            groups[row['part_id']].append(row)
    if not groups:
        raise ValueError('empty manifest')
    limits = {k: v for k, v in vars(args).items()
              if k in ('patchcore','efficientad') and v is not None}
    writer = csv.writer(sys.stdout)
    writer.writerow(['part_id','qc','yolo','combined'])
    for pid, rows in groups.items():
        qc, = {r['qc'] for r in rows}
        if qc not in ('OK','NG'):
            raise ValueError('expected OK/NG')
        writer.writerow([pid, qc, inspect_part(rows,args.views).value,
                         inspect_part(rows,args.views,limits).value])


def fuse(args):
    from PIL import Image
    images = [Image.open(p).convert('RGB') for p in args.images]
    size, = {i.size for i in images}
    out = Image.new('RGB',size)
    mask = Image.new('L',size)
    for i, pixels in enumerate(zip(*(im.getdata() for im in images))):
        xy = i % size[0], i // size[0]
        value = fuse_pixel(pixels)
        out.putpixel(xy,value or pixels[0])
        if value is None:
            mask.putpixel(xy,255)
    folder = Path(args.output)
    folder.mkdir(parents=True,exist_ok=False)
    out.save(folder/'fused.png')
    mask.save(folder/'review.png')


def infer(args):
    from PIL import Image
    from ultralytics import YOLO
    model = YOLO(args.weights, task='classify')
    def score(pic, size):
        result = model.predict(pic, imgsz=size, verbose=False, device='cpu')[0]
        index, = [i for i,name in result.names.items() if name==args.ng]
        return float(result.probs.data[index])
    writer = csv.writer(sys.stdout)
    writer.writerow(['image','method','p_ng','ms'])
    for path in args.images:
        im = Image.open(path).convert('RGB')
        for method in args.methods:
            start = time.perf_counter()
            if method == 'tile':
                prob = max(score(im.crop((x,y,min(x+640,im.width),min(y+640,im.height))),640)
                           for x in starts(im.width) for y in starts(im.height))
            else:
                prob = score(im,int(method))
            writer.writerow([path,method,prob,round((time.perf_counter()-start)*1000,2)])


def export(args):
    from ultralytics import YOLO
    print(YOLO(args.weights,task='classify').export(format='onnx',imgsz=640,dynamic=False,device='cpu'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
    for name,fn in [('infer',infer),('fuse',fuse),('evaluate',evaluate),('export',export)]:
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        if name in ('infer','export'):
            p.add_argument('weights')
        if name == 'infer':
            p.add_argument('images',nargs='+')
            p.add_argument('--ng',default='NG')
            p.add_argument('--methods',nargs='+',choices=['640','1280','tile'],default=['640'])
        if name == 'evaluate':
            p.add_argument('input')
            p.add_argument('--views',nargs='+',required=True)
            for model in ('patchcore','efficientad'):
                p.add_argument('--'+model,type=float)
        if name == 'fuse':
            p.add_argument('images',nargs=3)
            p.add_argument('output')
    args = parser.parse_args()
    args.fn(args)
