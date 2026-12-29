import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from candidate_union import ranked,combine,hit_rank


class UnionTest(unittest.TestCase):
    def setUp(self):
        self.full=[(80*i,0,'L12',i+1) for i in range(6)]

    def test_priority_spacing_and_fallback(self):
        tiles=[(72,72,'tiles',1),(90,73,'tiles',2)]
        result=combine(self.full,tiles)
        self.assertEqual(result[:3],self.full[:3])
        self.assertEqual(result[3],tiles[1])
        self.assertEqual(result[4:],self.full[3:5])
        self.assertEqual(combine(self.full,[]),self.full)

    def test_coverage(self):
        self.assertEqual(hit_rank(self.full,36,36),1)
        self.assertEqual(hit_rank(self.full,37,36),0)
        self.assertEqual(hit_rank(self.full,400,0),6)

    def test_mask_and_empty(self):
        a=np.zeros((150,150))
        a[0,0],a[140,140]=np.nan,2
        self.assertEqual(ranked(a,np.ones_like(a,bool),'tiles'),[(140,140,'tiles',1)])
        self.assertEqual(ranked(a,np.zeros_like(a,bool),'tiles'),[])
