import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from lighting import normalize, METHODS
from light_stress import probes
from qc_metrics import evaluate, confusion


class LightingTest(unittest.TestCase):
    def test_constant(self):
        for method in METHODS:
            for value in (0,128,255):
                rgb = np.full((80,80,3),value,np.uint8)
                result = normalize(rgb,method)
                self.assertEqual(result.dtype,np.uint8)
                self.assertEqual(result.shape,rgb.shape)
                self.assertTrue((rgb==value).all())

    def test_line(self):
        rgb = np.full((80,80,3),100,np.uint8)
        row = dict(image='a',rank=1,x=40,y=40,radius=25)
        result = list(probes(rgb,np.ones((80,80),bool),[row],42))
        self.assertEqual(result[0][-3:],[18,18,42])
        self.assertEqual(len(result),3)


class QCTest(unittest.TestCase):
    def setUp(self):
        self.labels = [dict(image=n,label=l,part=n,split='test',width=80,height=80,points=p)
                       for n,l,p in [('a','NG',[[40,40],[75,75]]),('b','OK',[])]]
        self.loc = [dict(image=n,x=x,y=x,radius=5,rank=i,hold='0')
                    for n in 'ab' for i,x in enumerate([10,40],1)]
        self.pred = [dict(image=n,score=v,method='raw',hold='0',coverage=1.,iou=.8)
                     for n,v in [('a',.7),('b',.3)]]

    def test_counts(self):
        d = evaluate(self.labels,self.loc,self.pred,threshold=.7)
        self.assertEqual(d['classification']['accuracy'],1)
        self.assertEqual(d['top1_rate'],0)
        self.assertEqual(d['top3_rate'],1)
        self.assertEqual(d['point_coverage'],.5)

    def test_guard(self):
        self.pred[0]['hold']='1'
        d = evaluate(self.labels,self.loc,self.pred,threshold=.5)
        self.assertEqual(d['manual_review'],1)
        self.assertIsNone(d['classification']['accuracy'])
        self.assertIsNone(d['top3_rate'])
        self.assertIsNone(confusion([])['precision'])

    def test_leakage(self):
        self.labels[0].update(part='b',split='cal')
        with self.assertRaises(ValueError):
            evaluate(self.labels,self.loc,self.pred)

    def test_missing(self):
        with self.assertRaises(ValueError):
            evaluate(self.labels[:1],self.loc,self.pred)
        self.labels[0]['points']=[]
        with self.assertRaises(ValueError):
            evaluate(self.labels,self.loc,self.pred)

    def test_sweep(self):
        from thresholds import sweep
        for r in self.labels:
            r['split']='cal'
        self.assertEqual([r['threshold'] for r in sweep(self.labels,self.loc,self.pred,'raw')],
                         [0,.3,.7,2])
        self.labels[0]['split']='test'
        with self.assertRaises(ValueError):
            sweep(self.labels,self.loc,self.pred,'raw')
