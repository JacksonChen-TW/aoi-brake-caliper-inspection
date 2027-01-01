import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import torch
from multilevel62 import Probe, VARIANTS
from summary62 import summary,validate


class DepthTests(unittest.TestCase):
    def test_channel_selection(self):
        x = torch.randn(5,3,384)
        head = Probe('L12',torch.ones(384),torch.zeros(384))
        y = head(x)
        x[:,:2] = 9.
        self.assertTrue(torch.equal(y,head(x)))

    def test_gradient(self):
        x = torch.randn(10,3,384,requires_grad=True)
        head = Probe('L4_8_12',torch.ones(384),torch.zeros(384))
        head(x).sum().backward()
        self.assertTrue((x.grad.abs().sum((0,2))>0).all())

    def test_pair_validation(self):
        rows = [dict(method=m,image='i',parent='p',fold=0,kind='scratch',zone='mid',
                     radius=5,strength=10,x518=50,y518=50,before_rank=0,after_rank=1,
                     before_pts='13,50',after_pts='14,50',before_count=1,after_count=1)
                for m in ['linear','lora',*VARIANTS]]
        self.assertEqual(next(summary(rows))['gained'],1)
        with self.assertRaises(ValueError):
            validate(rows[:-1])
        rows[0]['fold']=1
        with self.assertRaises(ValueError):
            validate(rows)
        rows[0].update(fold=0,after_rank=0)
        with self.assertRaises(ValueError):
            validate(rows)
