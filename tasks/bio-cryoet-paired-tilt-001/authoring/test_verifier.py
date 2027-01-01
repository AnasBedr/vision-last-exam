import importlib.util
import itertools
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('evaluate',ROOT/'tests/evaluate.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
GT=ROOT/'tests/gt.json';answer=json.loads(GT.read_text())
KEYS=list(answer['tilt_angles_deg'])

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.p=Path(self.tmp.name)/'answer.json'
    def tearDown(self): self.tmp.cleanup()
    def evaluate(self,x):
        self.p.write_text(x if isinstance(x,str) else json.dumps(x))
        return ev.grade(GT,self.p)
    def test_all_admissible(self):
        scores=[]
        for mags in itertools.permutations([3,6,9]):
            for signs in itertools.product([-1,1],repeat=3):
                pred={}
                for f,m,s in zip('abc',mags,signs):
                    pred[f'field_{f}_01']=m*s;pred[f'field_{f}_02']=-m*s
                r=self.evaluate({'tilt_angles_deg':pred});self.assertTrue(r['valid']);scores.append(r['reward'])
        self.assertEqual(len(scores),48)
        self.assertEqual(sum(scores),1)
    def test_wrong_pairs(self):
        v=answer['tilt_angles_deg'].copy()
        v['field_a_01'],v['field_b_01']=v['field_b_01'],v['field_a_01']
        self.assertFalse(self.evaluate({'tilt_angles_deg':v})['valid'])
    def test_missing(self):self.assertEqual(ev.grade(GT,self.p)['reward'],0)
    def test_bad_inputs(self):
        v=answer['tilt_angles_deg']
        cases=[None,[],{}, {'tilt_angles_deg':{}},
               {'tilt_angles_deg':v,'extra':0},
               {'tilt_angles_deg':{**v, 'reference_positive':30}},
               {'tilt_angles_deg':{**v,KEYS[0]:float(v[KEYS[0]])}},
               {'tilt_angles_deg':{**v,KEYS[0]:str(v[KEYS[0]])}},
               {'tilt_angles_deg':{**v,KEYS[0]:True}},
               {'tilt_angles_deg':{**v,KEYS[0]:v[KEYS[1]]}},
               {'tilt_angles_deg':{**v,KEYS[0]+' ':v[KEYS[0]]}},
               '{"tilt_angles_deg":null,"tilt_angles_deg":{}}',
               '{"tilt_angles_deg":{"field_a_01":NaN}}',
               '{"tilt_angles_deg":{"field_a_01":Infinity}}',
               '{"tilt_angles_deg":{"field_a_01":-Infinity}}',
               '{"tilt_angles_deg":{"field_a_01":1,"field_a_01":2}}',
               'not json']
        for x in cases:
            with self.subTest(x=repr(x)):self.assertEqual(self.evaluate(x)['reward'],0)
        self.p.write_bytes(b'\xed\xa0\x80');self.assertEqual(ev.grade(GT,self.p)['reward'],0)
    def test_symlink(self):
        self.p.symlink_to(GT);self.assertEqual(ev.grade(GT,self.p)['reward'],0)
    def test_oversize(self):
        self.p.write_bytes(b' '*(65537));self.assertEqual(ev.grade(GT,self.p)['reward'],0)
if __name__=='__main__': unittest.main()
