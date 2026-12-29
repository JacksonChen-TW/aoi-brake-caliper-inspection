import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from adaptive_gate import gate
from dual_branch import normalize


class GateTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((100,100,3),100,np.uint8)
        self.mask = np.ones((100,100),bool)
        self.a = np.arange(10000,dtype=float).reshape((100,100))

    def weights(self,rgb):
        return gate(rgb,self.mask,self.a,self.a)[1]

    def test_photometry(self):
        normal = self.weights(self.rgb)
        bright = self.weights(self.rgb+150)
        self.rgb[::2] = 10
        textured = self.weights(self.rgb)
        self.assertTrue((bright<normal).all() and (normal<textured).all())

    def test_foreground(self):
        self.mask[:40] = False
        h,w = gate(self.rgb,self.mask,self.a,self.a)
        np.testing.assert_allclose(h,normalize(self.a,self.mask),atol=1e-6)
        self.assertFalse(w[:40].any())
        self.assertTrue((w[40:]>=.1999).all() and (w[40:]<=.9001).all())
        self.rgb[:40] = 255
        np.testing.assert_allclose(w,self.weights(self.rgb))

    def test_convex(self):
        b = self.a[::-1]
        h,w = gate(self.rgb,self.mask,self.a,b)
        x,y = [normalize(v,self.mask) for v in (self.a,b)]
        np.testing.assert_allclose(h,w*x+(1-w)*y)
