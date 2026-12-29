import sys
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from tile_bank import extract_tiles
from tile_maps import blend_weight,score,tile_data


class TileTest(unittest.TestCase):
    def test_blend(self):
        x = np.arange(50)
        left,right = [blend_weight(x,i) for i in range(2)]
        np.testing.assert_allclose(left+right,1)
        self.assertTrue((left[:20]==1).all())
        self.assertTrue((right[30:]==1).all())
        self.assertTrue((np.diff(left[20:30])<0).all())

    def test_landscape(self):
        im=Image.new('RGB',(900,530))
        with self.assertRaises(ValueError):
            extract_tiles(im,Image.new('L',(518,518)),None)
        with self.assertRaises(ValueError):
            extract_tiles(im,Image.new('L',im.size),None)
        with self.assertRaises(ValueError):
            extract_tiles(Image.new('RGB',(500,600)),Image.new('L',(500,600)),None)

    def test_geometry_and_flat_seam(self):
        def fake(tile):
            self.assertEqual(tile.size,(420,476))
            return np.tile([1.,0.],(1020,1))
        im=Image.new('RGB',(900,500))
        q=extract_tiles(im,Image.new('L',im.size,255),fake)
        ref=dict(q,tokens=q['tokens'][...,::-1].copy())
        left,right=[tile_data(q,i) for i in (0,1)]
        np.testing.assert_allclose(left[1][left[3]>=20],right[1][right[3]<30])
        heat,mask,coverage=score(q,ref,np.eye(2,3),np.ones((518,518),bool))
        self.assertEqual(coverage,1)
        np.testing.assert_allclose(heat[mask],1,atol=1e-6)
        self.assertTrue(mask[259].all())

    def test_seam_baseline(self):
        from tile_compare import seam_fraction
        h = np.ones((518,518))
        p,q = seam_fraction(h,h>0)
        self.assertAlmostEqual(p,q)
        self.assertAlmostEqual(p,104/518)

    def test_probe_hit(self):
        from tile_compare import measure
        m = np.ones((518,518),bool)
        h = np.zeros((518,518))
        h[100,100] = 1
        line = h.copy()
        line[180:205,198:201] = 2
        result = measure(h,(h,m),(line,m),199,190,True)
        self.assertEqual(result[0],0)
        self.assertGreater(result[3],0)
        self.assertEqual(result[-2:],[1,1])
