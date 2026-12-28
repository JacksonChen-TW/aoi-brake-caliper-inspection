"""Embed local PNG crops in a standalone, offline, prediction-free QC page."""
import argparse
import base64
import csv
import json
from pathlib import Path
from PIL import Image


def build(images,pairs,output):
    with pairs.open(encoding='utf-8-sig') as f:
        names = sorted(r['image'] for r in csv.DictReader(f))
    if not names or len(names)!=len(set(names)):
        raise ValueError('Supply unique query names')
    items = []
    for name in names:
        if Path(name).name!=name or not name.endswith('.png'):
            raise ValueError('Expected flat PNG filenames')
        file = images/name
        with Image.open(file) as im:
            w,h = im.size
        src = 'data:image/png;base64,'+base64.b64encode(file.read_bytes()).decode()
        items.append(dict(image=name,width=w,height=h,src=src))
    html = (Path(__file__).parent/'qc/review.html').read_text(encoding='utf-8')
    with output.open('x',encoding='utf-8') as f:
        f.write(html.replace('__ITEMS__',json.dumps(items).replace('<',r'\u003c')))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('images','pairs','output'):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    build(a.images,a.pairs,a.output)
