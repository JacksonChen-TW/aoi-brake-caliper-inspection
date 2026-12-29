import sys
import unittest
from pathlib import Path
from collections import Counter

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from random_probes import design,select
from random_tiles import subset
from random_metrics import summarize


class SpatialProbeTest(unittest.TestCase):
    def test_sampling(self):
        rows=[dict(image=str(i),reference=str(i%4)+'ref',hold=str(int(i>=25))) for i in range(31)]
        chosen=select(rows,25,np.random.default_rng(1))
        self.assertTrue(all(r['hold']=='0' for r in chosen))
        self.assertEqual(len({r['image'] for r in chosen}),25)
        with self.assertRaises(ValueError):
            select(rows,26,np.random.default_rng(0))

    def test_design(self):
        rgb=np.tile(np.linspace(10,240,640,dtype=np.uint8)[None,:,None],(440,1,3))
        mask=np.ones(rgb.shape[:2],bool)
        def make():return list(design(rgb,mask,1,np.random.default_rng(5)))
        a=make()
        self.assertEqual(a,make())
        self.assertEqual(Counter(r['zone'] for r in a),{'mid':10,'bright':10})
        for i,r in enumerate(a):
            self.assertTrue(all((s['x']-r['x'])**2+(s['y']-r['y'])**2>=576 for s in a[:i]))
        rows=[dict(parent=str(i),kind=r['kind'],strength=str(r['strength']),radius=str(r['radius']))
              for i in range(25) for r in a]
        selected=subset(rows)
        self.assertEqual(len(selected),100)
        self.assertEqual(set(Counter(r['kind'] for r in selected).values()),{20})
        self.assertEqual(set(Counter(r['parent'] for r in selected).values()),{4})

    def test_distances(self):
        before=[(10,20,'L12',1)]
        after=[(100,100,'L12',1),(300,300,'L12',2)]
        d=summarize(before,after,103,104)
        self.assertEqual((d['before_rank'],d['after_rank'],d['after_distance'],d['added_off_target']),
                         (0,1,5,1))
        self.assertIsNone(summarize([],[],0,0)['after_distance'])

class ArchiveTest(unittest.TestCase):
    def test_roundtrip(self):
        import tempfile
        import zipfile
        import csv
        from PIL import Image
        from random_probes import generate
        from probe_archive import compact,restore
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            images=root/'inputs'
            masks=root/'masks'
            images.mkdir()
            masks.mkdir()
            for name in ('q.png','r.png'):
                rgb=np.tile(np.linspace(15,235,540,dtype=np.uint8)[None,:,None],(340,1,3))
                Image.fromarray(rgb).save(images/name)
                Image.new('L',(540,340),255).save(masks/name)
            pairs=root/'pairs.csv'
            pairs.write_text('image,reference,hold\nq.png,r.png,0\n',encoding='utf-8')
            cases=root/'cases'
            generate(images,masks,pairs,cases,count=1)
            with (cases/'cases.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),20)
            archive=root/'pack.zip'
            compact(cases,images,masks,archive)
            with zipfile.ZipFile(archive) as pack:
                pack.extractall(root/'archive')
            restore(root/'archive',root/'copy')
            for folder in ('images','masks','targets'):
                for r in rows:
                    with Image.open(cases/folder/r['image']) as a, Image.open(root/'copy'/folder/r['image']) as b:
                        self.assertEqual(a.tobytes(),b.tobytes())

class CountsTest(unittest.TestCase):
    def test_denominator(self):
        from probe_summary import counts
        base=dict(x518='0',y518='0',before_count='1',after_count='1',
                  centers='3,4',baseline_centers='10,10')
        rows=[dict(base,before_rank=b,after_rank=a) for b,a in [(1,1),(1,0),(0,1),(0,0)]]
        result=counts(rows,1)
        self.assertEqual((result['before'],result['after'],result['lost'],result['gained']),(2,2,1,1))
        self.assertEqual(result['new_rate'],.5)
        self.assertIsNone(counts(rows[:2],1)['new_rate'])
        self.assertEqual(result['after_distance_median'],5.)
