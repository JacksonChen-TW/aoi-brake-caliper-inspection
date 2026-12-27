import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from shadow_audit import audit


class AuditTest(unittest.TestCase):
    def test_cost_of_suppression(self):
        row=dict(factor='shadow',level=.35,retake=0,learned=.2,shadow_bank=.1)
        result, = audit([dict(row,ng=0),dict(row,ng=1),dict(row,ng=1,retake=1)],.2)
        self.assertEqual(result['ok_flags_before'],1)
        self.assertEqual(result['ok_flags_after'],0)
        self.assertEqual(result['new_misses'],1)
        self.assertEqual(result['ng'],1)
        self.assertEqual(result['retakes'],1)

    def test_bad_bank(self):
        row=dict(factor='shadow',level=.35,retake=0,learned=.1,shadow_bank=.3,ng=0)
        with self.assertRaises(ValueError):
            list(audit([row],.2))

    def test_augmented_sweep(self):
        import csv
        import tempfile
        try:
            import torch
            from stress import np, sweep
        except ModuleNotFoundError as exc:
            if exc.name in ('torch', 'numpy', 'PIL'):
                self.skipTest('requires torch, NumPy and Pillow')
            raise

        def extract(image):
            patches = np.asarray(image, dtype=float).reshape(16,14,16,14,3)
            return patches.mean((1,3)).reshape(-1,3) + 1

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'report'
            sweep(out, extract, pairs=1, augment=True)
            with (out/'cases.csv').open() as stream:
                rows = list(audit(csv.DictReader(stream), .2))
            self.assertEqual(len(rows), 19)
            self.assertEqual(sum(r['factor']=='shadow_scratch' for r in rows), 3)
            for r in rows:
                self.assertEqual(r['ok'] + r['ng'] + r['retakes'], 2)
                self.assertLessEqual(r['ok_flags_after'], r['ok_flags_before'])
                self.assertEqual(r['ng_missed_before'] + r['new_misses'], r['ng_missed_after'])
