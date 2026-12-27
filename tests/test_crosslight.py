import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
try:
    from crosslight import attend, demo, study, np
except ModuleNotFoundError as exc:
    if exc.name not in ('numpy','PIL'):
        raise
    attend=None


@unittest.skipUnless(attend,'requires NumPy and Pillow')
class CrossLightTest(unittest.TestCase):
    def test_one_light(self):
        tokens=np.eye(3)[:,None,:]
        np.testing.assert_allclose(attend(tokens,np.array([[0.],[1.],[0.]])),[[0,1,0]])
        with self.assertRaises(ValueError):
            attend(tokens,np.zeros((3,1)))

    def test_permutation(self):
        tokens=np.eye(3)[:,None,:]
        coverage=np.array([[.1],[.8],[.3]])
        np.testing.assert_allclose(attend(tokens,coverage),attend(tokens[::-1],coverage[::-1]))

    def test_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'photos'
            demo(root)
            (root/'6/left.png').write_bytes((root/'0/left.png').read_bytes())
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                study(root,Path(tmp)/'result',None,.2)
