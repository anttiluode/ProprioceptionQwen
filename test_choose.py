import unittest
import torch
from choose import build_trial,experiment,summarize,report
from test_cut import Cut,TinyTokenizer

class Choose(unittest.TestCase):
    setUp = Cut.setUp

    def test_prompts_differ_by_one_token(self):
        for kind in ('word','clue'):
            a,p,q = build_trial(TinyTokenizer(),kind,'ocean','fire',1,[7,8,9])
            b,p2,q2 = build_trial(TinyTokenizer(),kind,'ocean','fire',2,[7,8,9])
            self.assertEqual((len(a),p,q),(len(b),p2,q2))
            self.assertEqual(sum(x!=y for x,y in zip(a,b)),1)

    def test_pipeline_and_sealed_is_zero(self):
        rows = experiment(self.model,TinyTokenizer(),['ocean','fire'],2)
        stats = summarize(rows)
        for kind in ('word','clue'):
            self.assertEqual(stats[kind+'/sealed/all']['steer'][0],0)
            self.assertEqual(stats[kind+'/sealed/all']['choice'][0],.5)
        self.assertIn('/2 sentences',report(stats))

if __name__=='__main__':
    unittest.main()
