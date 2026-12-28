"""Run frozen AOI inspection for new PNG crops, masks and fixed reference pairs."""
import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np
from build_review import build
from lighting import analyze
from local_review import run as locate
from structure_review import run as compare
from spatial import encoder
from qc_metrics import read


def batch(images,masks,pairs,output,extract):
    records = read(pairs)
    if not records or any(r['hold'] not in ('0','1') for r in records):
        raise ValueError('Supply image,reference,hold with explicit 0 or 1 flags')
    if any(not n.endswith('.png') or Path(n).name!=n
           for row in records for n in (row['image'],row['reference'])):
        raise ValueError('Use flat PNG filenames')
    refs = {hashlib.sha256((images / r['reference']).read_bytes()).digest() for r in records}
    if any(hashlib.sha256((images / r['image']).read_bytes()).digest() in refs for r in records):
        raise ValueError('Query duplicates a reference')
    output.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        def cached(im):
            path = Path(tmp)/(hashlib.sha256(im.tobytes()).hexdigest()+'.npy')
            if not path.exists():
                np.save(path,extract(im))
            return np.load(path,allow_pickle=False)
        build(images,pairs,output/'AOI_QC.html')
        locate(images,masks,pairs,output/'windows',cached)
        locations = output/'windows/locations.csv'
        analyze(images,masks,pairs,output/'lighting',cached)
        if all(r['rank'] for r in read(locations)):
            compare(images,masks,locations,output/'structure')
        else:
            (output/'manual_review.txt').write_text('Unmatched windows require review. Structure comparison skipped.\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('images','masks','pairs','output','model'):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    batch(a.images,a.masks,a.pairs,a.output,encoder(str(a.model),True))
