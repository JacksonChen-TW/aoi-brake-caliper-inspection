import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from fusion import fuse, peak, risks


class FusionTest(unittest.TestCase):
    def test_support_and_weights(self):
        a = np.array([[1.,.81,1.,1.]])
        b = np.array([[1.,1.,0.,1.]])
        valid = np.array([[True,True,True,False]])
        edge = np.array([[True,False,False,False]])
        raw, adjusted = fuse(a,b,valid,edge,edge)
        np.testing.assert_allclose(raw, [[1,.9,0,0]])
        np.testing.assert_allclose(adjusted, [[.56,.9,0,0]])
        self.assertEqual(peak(adjusted),(0,1))

    def test_empty(self):
        self.assertIsNone(peak(np.zeros((3,3))))

    def test_local_highlight(self):
        image = np.zeros((64,64,3),dtype='uint8')
        image[30:36,30:36] = 255
        edge, bright = risks(np.ones((64,64),bool),image)
        self.assertTrue(edge[0,0] and bright[32,32])
        self.assertFalse(edge[32,32] or bright[0,0])
