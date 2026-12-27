import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
try:
    from stress import render, sweep, np, LEVELS
except ModuleNotFoundError as exc:
    if exc.name not in ('numpy','PIL'):
        raise
    render=None


@unittest.skipUnless(render,'requires NumPy and Pillow')
class StressTest(unittest.TestCase):
    def test_paired_scratch_width(self):
        for width in LEVELS['scratch']:
            ok=dict(render(3,False,'scratch',width))['left']
            ng=dict(render(3,True,'scratch',width))['left']
            self.assertEqual(np.any(ok!=ng,axis=2).sum(),11*width)

    def test_shift_moves_glare(self):
        for offset in LEVELS['shift']:
            left=dict(render(2,False,'shift',offset))['left']
            self.assertTrue((left[32,15+offset]==255).all())

    def test_report(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest('requires torch')
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'report'
            def extract(image):
                return np.asarray(image,dtype=float).reshape(16,14,16,14,3).mean((1,3)).reshape(-1,3)+1
            sweep(out,extract,pairs=1)
            with (out/'summary.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),78)
            for r in rows:
                self.assertEqual(sum(int(r[k]) for k in ('ng_scored','ok_scored','retakes')),2)
                self.assertLessEqual(int(r['ng_missed']),int(r['ng_scored']))
            self.assertTrue(any(int(r['retakes']) for r in rows))
