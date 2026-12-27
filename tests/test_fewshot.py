import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
try:
    from fewshot import study, auc, np
    from PIL import Image
except ModuleNotFoundError as exc:
    if exc.name not in ('numpy','PIL'):
        raise
    study=None


@unittest.skipUnless(study,'requires NumPy and Pillow')
class StudyTest(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(auc([1,2],[2]),.75)

    def test_nested_banks_and_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=['part_id,split,qc,view,image,usable']
            for i in range(4):
                Image.new('RGB',(14,14),(i,0,0)).save(root/f'{i}.png')
                rows.append(f"{i},{'train' if i<2 else 'val'},{'NG' if i==3 else 'OK'},a,{i}.png,1")
            rows += ['4,test,OK,a,never_read.png,1','5,val,NG,a,missing.png,0']
            m=root/'m.csv'
            m.write_text('\n'.join(rows))
            def extract(im):
                return np.array([[0,1] if im.getpixel((0,0))[0]==3 else [1,0]])
            result=study(m,root/'out',extract,['a'],[1,2],3,14)
            self.assertEqual(result[1]['unique_banks'],1)
            self.assertEqual(result[0]['excluded_val'],1)
            self.assertEqual(result[1]['mean_auc'],1)
            with (root/'out/references.csv').open() as f:
                refs=list(csv.DictReader(f))
            for i in range(0,9,3):
                self.assertEqual(refs[i]['part_id'],refs[i+1]['part_id'])
            with self.assertRaisesRegex(ValueError,'Only 2'):
                study(m,root/'bad',extract,['a'],[3],1,14)
