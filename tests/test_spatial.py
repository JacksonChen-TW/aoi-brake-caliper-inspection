import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
try:
    from spatial import register, match, np
except ModuleNotFoundError as exc:
    if exc.name not in ('cv2','numpy','PIL'):
        raise
    register=None


@unittest.skipUnless(register,'requires OpenCV, numpy and Pillow')
class SpatialTest(unittest.TestCase):
    def test_registration(self):
        a=np.zeros((128,128),bool)
        a[12:56,18:88]=True
        a[40:70,35:60]=True
        b=np.roll(a,(9,12),(0,1))
        matrix,before,after=register(a,b)
        self.assertGreater(after,before)
        self.assertGreater(after,.98)
        np.testing.assert_allclose(matrix[:,2],[12,9],atol=1)

    def test_no_remote_match(self):
        q=np.array([[1.,0.],[1.,0.]])
        r=np.eye(2)
        scores=match(q,r,np.array([[0,0],[200,0]]),np.array([[100,0],[1,0]]),np.eye(2,3),10)
        self.assertEqual(scores[0],1)
        self.assertTrue(np.isnan(scores[1]))

    def test_empty_mask(self):
        with self.assertRaises(ValueError):
            register(np.zeros((32,32),bool),np.ones((32,32),bool))
