from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from audit import audit, write


class AuditTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.rows, self.scores = [], []
        for pid, split, qc, prob in [('a','train','OK',0), ('b','val','OK',.19),
                                     ('c','val','NG',.35), ('d','test','NG',.03),
                                     ('e','test','OK',.01)]:
            for view in ('front','back'):
                image = pid + view
                (self.root/image).write_text(image)
                self.rows.append(dict(part_id=pid, split=split, qc=qc, view=view,
                                      image=image, usable=1))
                if split != 'train':
                    self.scores.append(dict(image=image, method='640', p_ng=prob))

    def run_audit(self):
        m, p = self.root/'manifest.csv', self.root/'pred.csv'
        write(m, self.rows)
        write(p, self.scores)
        return audit(m,p,['front','back'])

    def test_holdout_escape_and_missing_view(self):
        self.scores.pop()
        grid, (val,test), cases = self.run_audit()
        self.assertEqual(len(grid), 50)
        self.assertEqual((val['passed_ok'],val['escaped_ng']), (1,0))
        self.assertEqual((test['escaped_ng'],test['review']), (1,1))
        self.assertEqual(cases[-1]['missing_or_invalid'], 'back')
        self.scores[-2]['p_ng'] = .99
        self.assertEqual(self.run_audit()[1][1]['auto_pass_conf'], test['auto_pass_conf'])

    def test_leak(self):
        self.rows[2]['part_id'] = 'a'
        with self.assertRaisesRegex(ValueError, 'crosses splits'):
            self.run_audit()

    def test_copy(self):
        (self.root/'efront').write_text('afront')
        with self.assertRaisesRegex(ValueError, 'Identical files'):
            self.run_audit()
