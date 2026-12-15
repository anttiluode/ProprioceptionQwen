import unittest
import torch
from carry import add_at,experiment,report
from choose import build_trial
from cut import mask_for,run
from test_cut import Cut,TinyTokenizer

class Carry(unittest.TestCase):
    setUp = Cut.setUp

    def plain(self, words, row):
        first,second = row['pair'][::-1] if row['swapped'] else row['pair']
        tok = TinyTokenizer()
        ids,p,q = build_trial(tok,'clue',first,second,row['chosen'],
                              tok.encode('The clerk checked.'))
        other = second if row['named']==first else first
        logits,_ = run(self.model,torch.tensor([ids]),mask_for(self.model,len(ids),p,'cut',q))
        return float(logits[tok.encode(' '+row['named'])[0]]-logits[tok.encode(' '+other)[0]])

    def test_loud_one_is_the_plain_cut_and_zero_slot_changes_nothing(self):
        import carry
        saved,carry.SENTENCES = carry.SENTENCES,['The clerk checked.','We counted chairs.']
        try:
            words = ['ocean','fire','moon','snow']
            rows = experiment(self.model,TinyTokenizer(),words,2,loud=(1,4),slot=(0,8))
        finally:
            carry.SENTENCES = saved
        first = [r for r in rows if r['passage']==0]
        for r in first:
            if r['setting'] in ('loud-1','slot-0'):
                self.assertAlmostEqual(r['margin'],self.plain(words,r),places=4)
        self.assertEqual(len(rows),2*2*4*4)
        self.assertIn('chosen setting',report(rows))
        self.assertFalse(any(m._forward_pre_hooks for m in self.model.model.layers))

if __name__=='__main__':
    unittest.main()
