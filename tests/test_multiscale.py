import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
try:
    from multiscale import dice, evaluate, np, Image
except ModuleNotFoundError as exc:
    if exc.name not in ('cv2','numpy','PIL'):
        raise
    evaluate=None


@unittest.skipUnless(evaluate,'requires OpenCV, NumPy and Pillow')
class ScaleTest(unittest.TestCase):
    def test_radius_in_reference_coordinates(self):
        for size in (518,770):
            center=size//2
            query=(np.ones((size,size),bool),np.array([[1.,0.]]),
                   np.array([[center,center]]),Image.new('RGB',(size,size)))
            reference=(None,np.eye(2),np.array([[center+round(size*.13),center],
                                                [center+round(size*.10),center]]),None)
            score,peak,coverage,_,_=evaluate(query,reference,np.eye(2,3),size)
            self.assertEqual(score,1.)
            self.assertEqual(coverage,1.)
            np.testing.assert_allclose(peak,[.5,.5])

    def test_missing_match(self):
        query=(np.ones((518,518),bool),np.eye(2),np.array([[7,7],[21,7]]),
               Image.new('RGB',(518,518)))
        ref=(None,np.eye(2),np.array([[205,205],[219,205]]),None)
        self.assertEqual(evaluate(query,ref,np.eye(2,3),518)[:3],(None,None,0.))

    def test_overlap(self):
        a=np.array([True,True,False])
        b=np.array([False,True,True])
        self.assertEqual(dice(a,b),.5)
        self.assertEqual(dice(a,a),1)
        self.assertIsNone(dice(a,None))
