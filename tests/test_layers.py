import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from layer_compare import attend, combine
from layer_metrics import percentile


class LayerTests(unittest.TestCase):
    def test_neighborhood(self):
        q = np.eye(2)
        hard,soft = attend(q,q,np.array([[False,True],[False,True]]))
        np.testing.assert_allclose(hard,[1,0])
        np.testing.assert_allclose(soft,hard)

    def test_missing(self):
        with self.assertRaises(ValueError):
            attend(np.eye(2),np.eye(2),np.zeros((2,2),bool))

    def test_fusion(self):
        a = np.tile(np.arange(10.)[:,None],(1,4))
        scores,weights = combine(a,a)
        np.testing.assert_allclose(weights,.25)
        np.testing.assert_allclose(scores[:,4],scores[:,6])
        a[:,0] *= -1
        self.assertLess(combine(a,a)[1][0],.25)

    def test_flat(self):
        a = np.zeros((80,80))
        self.assertEqual(percentile(a,a==0,40,40),50.)
