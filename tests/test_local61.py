import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from local61 import features, hit, rank, decode
from PIL import Image
import numpy as np


class MockModel:
    def predict_proba(self, f):
        return np.column_stack([1-f,f])


class LocalTest(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(hit(decode('37,0 36,36'),(0,0)),2)
        self.assertEqual(hit([], (0,0)),0)

    def test_fusion(self):
        sample = np.arange(10)/10, np.column_stack([np.arange(10)*50,np.zeros(10)])
        old = [(450,0),(350,0),(250,0),(201,0)]
        self.assertEqual(rank(MockModel(),sample,old),old[:3]+[(150,0),(50,0)])

    def test_mask(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'sample.png'
            Image.new('L',(240,120),255).save(p)
            f,pts = features(p,p)
            self.assertEqual(f.shape,(len(pts),24))
            self.assertTrue(np.isfinite(f).all())
            self.assertTrue((pts[:,1]>=129).all())
            Image.new('L',(240,120),0).save(p)
            with self.assertRaises(ValueError):
                features(p,p)
