import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from aoi.inspection import Decision, inspect_part, starts, fuse_pixel


class InspectionTest(unittest.TestCase):
    def test_edges(self):
        for n in (1, 640, 641, 4032):
            covered = {x for i in starts(n) for x in range(i, min(i+640,n))}
            self.assertEqual(covered, set(range(n)))

    def test_incomplete(self):
        a = dict(view='A', usable='1', p_ng=.02)
        b = dict(a, view='B')
        for rows in ([], [a], [a,a], [a,dict(b,usable='0')], [a,dict(b,p_ng='nan')]):
            self.assertEqual(inspect_part(rows, ['A','B']), Decision.REVIEW)
        self.assertEqual(inspect_part([a,b], ['A','B']), Decision.AUTO_PASS)
        self.assertEqual(inspect_part([a,dict(b,p_ng=.5)], ['A','B']), Decision.REJECT)

    def test_anomaly(self):
        for score in (None, 'nan', .4, .8):
            row = dict(view='A', usable='1', p_ng=.02, patchcore=score)
            self.assertEqual(inspect_part([row], ['A'], {'patchcore':.4}), Decision.REVIEW)

    def test_exposure(self):
        dark, bright, mid = (0,)*3, (255,)*3, (90,)*3
        self.assertIsNone(fuse_pixel([dark, bright, dark]))
        self.assertEqual(fuse_pixel([dark, bright, mid]), mid)
