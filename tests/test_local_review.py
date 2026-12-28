import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from local_review import locate,unpad


class LocalReviewTest(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((120,200),128,np.uint8)
        self.mask = np.ones_like(self.gray,bool)
        self.heat = np.ones_like(self.gray,float)

    def test_light_and_dark_line(self):
        for value in (0,255):
            self.gray[45:80,99:102] = value
            x,y,*_ = locate(self.heat,self.gray,self.mask)[0]
            self.assertTrue(99<=x<=101 and 45<=y<80)

    def test_spacing_and_mask(self):
        self.mask[:,:50] = False
        points = locate(self.heat,self.gray,self.mask)
        self.assertEqual(len(points),3)
        for i,(x,y,r,*_) in enumerate(points):
            self.assertGreaterEqual(x,50)
            for a,b,*_ in points[:i]:
                self.assertGreater(max(abs(a-x),abs(b-y)),2*r)

    def test_zero(self):
        self.assertFalse(locate(self.heat*0,self.gray,self.mask))

    def test_unpad(self):
        canvas = np.zeros((518,518),float)
        canvas[129:388] = 1
        for field,shape in [(canvas,(100,200)),(canvas.T,(200,100))]:
            np.testing.assert_allclose(unpad(field,shape),np.ones(shape))
