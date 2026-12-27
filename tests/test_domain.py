import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
try:
    from domain import compare, np
    from PIL import Image
except ModuleNotFoundError as exc:
    if exc.name not in ('numpy','PIL'):
        raise
    compare=None


@unittest.skipUnless(compare,'requires NumPy and Pillow')
class DomainTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.rows=['part_id,split,domain,qc,view,image,usable',
                   'a,train,lab,OK,f,0.png,1','b,train,factory,OK,f,1.png,1',
                   'c,val,factory,OK,f,2.png,1','d,val,factory,NG,f,3.png,1',
                   'e,test,factory,NG,f,not-read.png,1','f,val,factory,OK,f,missing.png,0']
        for i in range(4):
            Image.new('RGB',(14,14),(i,0,0)).save(self.root/f'{i}.png')

    def evaluate(self):
        def extract(im):
            return np.array([[[1,0],[0,1],[0,1],[-1,0]][im.getpixel((0,0))[0]]])
        path=self.root/'manifest.csv'
        path.write_text('\n'.join(self.rows))
        return compare(path,self.root/'out',extract,['f'],.5,14)

    def test_shift_and_incomplete_review(self):
        raw,aligned=self.evaluate()
        self.assertEqual((raw['ok_review'],aligned['ok_review']), (2,1))
        self.assertEqual((aligned['ng_missed'],aligned['incomplete']), (0,1))

    def test_forbid_ng_calibration(self):
        self.rows[2]=self.rows[2].replace('OK','NG')
        with self.assertRaisesRegex(ValueError,'Missing OK'):
            self.evaluate()

    def test_leak(self):
        self.rows.append('b,val,factory,OK,g,other.png,1')
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            self.evaluate()
