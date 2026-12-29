import sys
from pathlib import Path
import unittest
import tempfile

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from adapter_features import frame
from adapter_train import folds,PatchHead,target_indices,loss,fit
from adapter_predict import restore


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.frozen=dict(weight=torch.ones(384),scale=torch.ones(384),bias=torch.zeros(384))

    def test_partition(self):
        rows=[dict(parent=str(j//20),image=str(j)) for j in range(500)]
        a=folds(rows)
        self.assertEqual(a,folds(list(reversed(rows))))
        for f in range(5):
            self.assertEqual(sum(a[r['parent']]==f for r in rows),100)
        with self.assertRaises(ValueError):
            folds(rows+rows)

    def test_zero_and_merge(self):
        torch.manual_seed(43)
        model=PatchHead(self.frozen,4)
        x,y=torch.randn(3,1536),torch.randn(3,384)
        original=model.head(torch.nn.functional.layer_norm(y,(384,),eps=1e-6)).flatten()
        torch.testing.assert_close(model(x,y),original)
        with torch.no_grad():
            model.up.weight.normal_(std=.01)
        merged=y+x@(model.up.weight@model.down.weight).T
        target=model.head(torch.nn.functional.layer_norm(merged,(384,),eps=1e-6)).flatten()
        torch.testing.assert_close(model(x,y),target,atol=1e-5,rtol=1e-4)

    def test_checkpoint(self):
        x,y=torch.randn(8,10,1536),torch.randn(8,10,384)
        model,hist=fit(x,y,list(range(8)),self.frozen,4,epochs=2)
        self.assertGreater(model.up.weight.abs().sum().item(),0)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'test.safetensors'
            save_file(model.state_dict(),str(path))
            torch.testing.assert_close(restore(path)(x,y),model(x,y))

    def test_labels(self):
        im=Image.new('RGB',(900,480))
        mask=Image.new('L',im.size,255)
        _,v=frame(im,mask)
        target=Image.new('L',im.size)
        target.paste(255,(445,235,455,245))
        i,n=target_indices(v,target,np.random.default_rng(0))
        self.assertNotIn(i,n)
        self.assertEqual(len(set(n)),8)
        with self.assertRaises(ValueError):
            target_indices(v,Image.new('L',im.size),np.random.default_rng(0))

    def test_pair_loss(self):
        a=torch.zeros(2,10)
        b=a.clone()
        b[:,0]=1
        b[:,1]=-1
        self.assertLess(loss(b),loss(a))
