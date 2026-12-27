import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'experiments'), str(root/'src')]
from aoi.synthetic import synthetic_caliper
try:
    from dino import np, Image, distances, run, encoder
except ModuleNotFoundError as exc:
    if exc.name not in ('numpy','PIL'):
        raise
    run = None


@unittest.skipUnless(run, 'requires NumPy and Pillow')
class DinoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.manifest = self.folder/'manifest.csv'
        self.output = self.folder/'report'
        self.rows = ['part_id,view,split,qc,image,usable']
        for i, (split,qc) in enumerate([('train','OK'),('train','NG'),('val','OK'),('val','NG')]):
            im = synthetic_caliper(defect=qc=='NG',seed=i)
            Image.fromarray(np.array(im,dtype='uint8')).save(self.folder/f'{i}.png')
            self.rows.append(f'{i},front,{split},{qc},{i}.png,1')

    def check_run(self, extract, size=28):
        self.manifest.write_text('\n'.join(self.rows))
        run(self.manifest,self.output,extract,size)
        with (self.output/'scores.csv').open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))

    def test_cosine(self):
        np.testing.assert_allclose(distances(np.eye(2),[np.array([[1.,0.]])]),[0,1])

    def test_review(self):
        self.rows += ['4,back,test,OK,4.png,0','5,front,test,OK,5.png,0']
        a,b,c,d = self.check_run(lambda im: np.ones((4,2)))
        self.assertEqual(a['references'],'1')
        self.assertEqual((c['status'],d['status']),('missing_reference','unusable'))
        self.assertEqual(c['dinov2'],'')
        self.assertEqual(np.load(self.output/'2.npy').shape,(2,2))

    def test_leak(self):
        self.rows[-1] = '0,back,val,OK,3.png,1'
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            self.check_run(lambda im: np.ones((4,2)))

    @unittest.skipUnless(os.getenv('DINO_LOCAL'), 'set DINO_LOCAL to offline weights folder')
    def test_pretrained(self):
        rows = self.check_run(encoder(os.environ['DINO_LOCAL'],True),518)
        for row in rows:
            self.assertTrue(0 <= float(row['dinov2']) <= 2)
            with Image.open(self.output/row['heatmap']) as im:
                self.assertEqual(im.size,(64,64))
        print('Synthetic OK / NG:',[r['dinov2'] for r in rows])
