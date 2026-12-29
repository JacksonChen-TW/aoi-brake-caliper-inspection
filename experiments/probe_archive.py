"""Store only changed patches plus shared lossless inputs. For trusted local datasets."""
import argparse
import io
from pathlib import Path
import zipfile
from PIL import Image,ImageChops
import csv


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def png(im):
    stream=io.BytesIO()
    im.save(stream,format='PNG')
    return stream.getvalue()


def compact(cases,images,masks,output):
    rows=read(cases/'cases.csv')
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as z:
        z.write(cases/'cases.csv','cases.csv')
        z.write(Path(__file__),'experiments/probe_archive.py')
        for n in sorted({r[k] for r in rows for k in ('parent','reference')}):
            z.write(images/n,'crops/'+n)
            z.write(masks/n,'masks/'+n)
        for r in rows:
            n=r['image']
            x,y=int(r['x']),int(r['y'])
            with Image.open(cases/'images'/n) as im:
                z.writestr('patches/'+n,png(im.crop((x-32,y-32,x+33,y+33))))


def restore(root,output):
    rows=read(root/'cases.csv')
    output.mkdir(parents=True,exist_ok=False)
    for d in ('images','masks','targets'):
        (output/d).mkdir()
    (output/'cases.csv').write_bytes((root/'cases.csv').read_bytes())
    for r in rows:
        n,p=r['image'],r['parent']
        if any(Path(t).name!=t or not t.endswith('.png') for t in (n,p)):
            raise ValueError('Use plain PNG filenames')
        original=Image.open(root/'crops'/p).convert('RGB')
        im=original.copy()
        patch=Image.open(root/'patches'/n).convert('RGB')
        im.paste(patch,(int(r['x'])-32,int(r['y'])-32))
        red,green,blue=ImageChops.difference(original,im).split()
        mask=ImageChops.lighter(ImageChops.lighter(red,green),blue).point(lambda x:255 if x else 0)
        if mask.histogram()[255]!=int(r['changed']):
            raise ValueError('Inconsistent patch: '+n)
        mask.save(output/'targets'/n)
        im.save(output/'images'/n,compress_level=1)
        Image.open(root/'masks'/p).convert('L').point(lambda x:255 if x>127 else 0).save(output/'masks'/n)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    restore(a.root,a.output)
