import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from dual_branch import normalize,branches,peaks


class DualBranchTest(unittest.TestCase):
    def test_scale_invariance_and_mask(self):
        a = np.arange(100.).reshape(10,10)
        mask = a>10
        u = normalize(a,mask)
        np.testing.assert_allclose(normalize(a*10+12,mask),u)
        self.assertFalse(u[~mask].any())

    def test_flat(self):
        m = np.ones((50,50),bool)
        h = normalize(m.astype(float),m)
        self.assertEqual(peaks(h,m),[])
        with self.assertRaises(ValueError):
            normalize(h,~m)

    def test_peak_spacing(self):
        a = np.zeros((200,200))
        a[20,20],a[50,60],a[180,180] = 5,4,2
        self.assertEqual(peaks(a,a>=0),[(20,20),(180,180)])

    def test_identical_branches(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'case.npz'
            a = np.arange(100.).reshape(10,10)
            np.savez(path,keep=a>=0,L12=a,attention=2*a)
            mask,maps = branches(path)
            for k in ('L12_25','L12_50','L12_75'):
                np.testing.assert_allclose(maps[k],normalize(a,mask))
