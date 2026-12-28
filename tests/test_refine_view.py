import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from refine_view import fit, apply_fit, gate


class RefineViewTest(unittest.TestCase):
    def test_translation_and_center_change(self):
        b = np.random.default_rng(25).uniform(0,170,(104,104)).astype('float32')
        a = b[14:86,19:91].copy()
        params,_,ring = fit(a,b)
        self.assertEqual(params[1:],(0,1.,3,-2))
        np.testing.assert_allclose(apply_fit(b,params),a)
        a[24:48,35:37] = 255
        changed = fit(a,b)[0]
        self.assertEqual(params[1:],changed[1:])
        self.assertTrue(np.all((a-apply_fit(b,changed))[24:48,35:37]>80))

    def test_flat(self):
        self.assertIsNone(fit(np.zeros((72,72),np.float32),
                              np.zeros((104,104),np.float32))[1])

    def test_holds(self):
        for hold,action in [('1','keep'),('0','check_light'),('0','check_view')]:
            self.assertEqual(gate(dict(hold=hold,action=action),.2,.8,.9,.9),'prior_hold')
        row = dict(hold='0',action='keep')
        self.assertEqual(gate(row,.2,.8,.9,.7),'support')
        self.assertEqual(gate(row,.3,.32,.9,.9),'weak_gain')
        self.assertEqual(gate(row,.2,.8,.9,.9),'refined')
