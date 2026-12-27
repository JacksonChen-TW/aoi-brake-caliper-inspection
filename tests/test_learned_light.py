import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
try:
    from learned_light import LightHead, fit, torch
except ModuleNotFoundError as exc:
    if exc.name != 'torch':
        raise
    torch = None


@unittest.skipUnless(torch, 'requires PyTorch')
class LearnedTest(unittest.TestCase):
    def test_mask(self):
        x = torch.eye(3)[None]
        head = LightHead(3)
        torch.testing.assert_close(head(x,torch.tensor([[1.,0.,0.]])),x[:,0])
        with self.assertRaises(ValueError):
            head(x,torch.zeros(1,3))

    def test_training_and_reload(self):
        torch.manual_seed(3)
        x = torch.nn.functional.normalize(torch.randn(32,3,8),dim=-1)
        q = torch.ones(32,3)
        torch.manual_seed(42)
        before = LightHead(8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            trained = fit([(x,q)],path,steps=5)
            self.assertFalse(torch.equal(before.query.weight,trained.query.weight))
            saved = torch.load(path/'head.pt',weights_only=True)
            reloaded = LightHead(saved['dim'])
            reloaded.load_state_dict(saved['state'])
            torch.testing.assert_close(trained(x,q),reloaded(x,q))
            torch.testing.assert_close(trained(x,q),trained(x.flip(1),q.flip(1)))
