import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from structure_review import compare, decision, crop


class StructureTest(unittest.TestCase):
    def test_shifted_copy(self):
        a = np.random.default_rng(42).uniform(0,100,(150,150)).astype('float32')
        b = np.roll(a,(-4,7),axis=(0,1))
        match = compare(a,b,75,75,28)
        self.assertEqual(match[2:],(7,-4))
        self.assertEqual(decision(False,False,False,*match[:2],.95,*match[2:]),'similar')

    def test_uncertain_inputs(self):
        for args in [(1,0,0,.9,.3,.9,0,0),(0,1,0,.9,.3,.9,0,0),
                     (0,0,1,.9,.3,.9,0,0),(0,0,0,.9,.01,.9,0,0),
                     (0,0,0,.9,.3,.4,0,0),(0,0,0,.9,.3,.9,24,0),
                     (0,0,0,.58,.3,.9,0,0)]:
            self.assertNotEqual(decision(*args),'similar')

    def test_flat_and_border(self):
        a = np.ones((100,100),np.float32)
        self.assertEqual(compare(a,a,50,50,20)[0],0)
        self.assertEqual(crop(a,0,0,5).sum(),25)
