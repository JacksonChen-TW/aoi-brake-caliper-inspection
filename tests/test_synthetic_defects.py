import sys
import unittest
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from synthetic_defects import TYPES,inject
from synthetic_metrics import changed_percentile,projected,windows
from candidate_union import hit_rank


class SyntheticTest(unittest.TestCase):
    def setUp(self):
        self.rgb=np.full((160,200,3),120,np.uint8)
        self.mask=np.ones((160,200),bool)

    def test_shape_and_contrast(self):
        for kind in TYPES:
            with self.subTest(kind=kind):
                a,sa=inject(self.rgb,self.mask,100,80,kind,10,20,1.)
                b,sb=inject(self.rgb,self.mask,100,80,kind,24,20,1.)
                c,sc=inject(self.rgb,self.mask,100,80,kind,24,50,1.)
                self.assertGreater(sb.sum(),sa.sum())
                self.assertGreater(abs(c.astype(int)-120).max(),abs(b.astype(int)-120).max())
                self.assertTrue(np.array_equal(sc,np.any(c!=self.rgb,axis=2)))
                self.assertTrue(np.all(self.rgb==120))

    def test_boundary(self):
        self.mask[80,100]=False
        with self.assertRaises(ValueError):
            inject(self.rgb,self.mask,100,80,'coating',10,20,0)
        with self.assertRaises(ValueError):
            inject(self.rgb,self.mask,15,80,'stain',10,20,0)
        with self.assertRaises(ValueError):
            inject(self.rgb,self.mask,100,80,'other',10,20,0)

    def test_constant_and_unsupported(self):
        a=np.ones_like(self.mask,dtype=float)
        self.assertEqual(changed_percentile(a,self.mask,self.mask),50.)
        self.assertIsNone(changed_percentile(a,self.mask,~self.mask))

    def test_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'target.png'
            _,m=inject(self.rgb,self.mask,100,80,'scratch',10,20,1.)
            Image.fromarray(m.astype('uint8')*255).save(path)
            self.assertTrue(projected(path)[259,259])

    def test_existing_hit_is_distinct_from_new_hit(self):
        h=np.zeros((518,518))
        h[90,90]=1.
        h[350,350]=.5
        mask=np.ones_like(h,bool)
        src={k:(h,mask) for k in ['L12','tiles','mix']}
        before=windows(src)
        h[200,200]=2.
        after=windows(src)
        for k in before:
            self.assertEqual(hit_rank(before[k],90,90),1)
            self.assertEqual(hit_rank(after[k],90,90),2)
            self.assertEqual(hit_rank(before[k],200,200),0)
            self.assertEqual(hit_rank(after[k],200,200),1)
