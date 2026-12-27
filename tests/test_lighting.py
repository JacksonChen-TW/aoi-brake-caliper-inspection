import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
try:
    from lighting import batch, LIGHTS, Image, np
except ModuleNotFoundError as exc:
    if exc.name not in ('numpy', 'PIL'):
        raise
    batch = None


@unittest.skipUnless(batch, 'requires Pillow and NumPy')
class LightingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/'photos'
        self.out = self.root.parent/'report'
        self.folder = self.root/'A'/'front'
        self.folder.mkdir(parents=True)
        for name in LIGHTS:
            Image.new('RGB', (2,129), 'white').save(self.folder/(name+'.png'))

    def run_batch(self):
        batch(self.root, self.out, ['front','back'])
        with (self.out/'lighting.csv').open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))

    def test_recovery_mask_and_missing_view(self):
        left = Image.new('RGB', (2,129), 'black')
        left.putpixel((0,128), (70,90,110))
        left.save(self.folder/'left.png')
        roi = Image.new('L', (2,129))
        roi.paste(255, (0,128,2,129))
        roi.save(self.folder/'roi.png')
        front, back = self.run_batch()
        self.assertEqual((front['pixels'],front['recovered'],front['unresolved']), ('2','1','1'))
        self.assertEqual(back['status'], 'check_input')
        with Image.open(self.out/'A/front/review.png') as im:
            self.assertEqual(np.asarray(im).sum(), 255)
        with Image.open(self.out/'A/front/fused.png') as im:
            self.assertEqual(im.getpixel((0,128)), (70,90,110))

    def test_mismatch(self):
        Image.new('RGB', (1,1)).save(self.folder/'left.png')
        self.assertEqual(self.run_batch()[0]['status'], 'check_input')
        self.assertFalse((self.out/'A/front/fused.png').exists())

    def test_dark_mask(self):
        Image.new('L', (2,129)).save(self.folder/'roi.png')
        self.assertIn('ROI', self.run_batch()[0]['reason'])
