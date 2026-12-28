import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from view_bank import decide, similarity


class ViewBankTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(reference=n, score=s, sim518=s, sim770=s, iou=.8)
                     for n,s in [('a',.8),('b',.6)]]

    def test_preserve_hold(self):
        self.assertEqual(decide(self.rows,'a',True)[2],'review_prior')
        self.assertEqual(decide(self.rows,'a',False)[2],'retain')
        self.assertEqual(decide(self.rows,'b',False)[2],'review_change')

    def test_disagree(self):
        self.rows[1]['sim770'] = .9
        self.assertEqual(decide(self.rows,'a',False)[2],'uncertain')

    def test_close(self):
        self.rows[1]['score'] = .79
        self.assertEqual(decide(self.rows,'a',False)[2],'uncertain')

    def test_bidirectional(self):
        a = (None,np.eye(2),np.array([[7,7],[145,7]]),None)
        b = (None,np.eye(2)[:1],np.array([[7,7]]),None)
        for q,r in [(a,b),(b,a)]:
            self.assertAlmostEqual(similarity(q,r,np.eye(2,3),518),.75)
