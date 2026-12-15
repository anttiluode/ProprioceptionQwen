import unittest
import torch
import test_cut
from selection import axes, ORDERS, contrasts, experiment, report, head_mask, trial


class Selection(unittest.TestCase):
    setUp = test_cut.Cut.setUp

    def test_isolation(self):
        ds = {(o,l):torch.tensor([2.,3.*o,4.*l,5.*o*l]) for o,l in ORDERS}
        out = axes(ds)
        torch.testing.assert_close(torch.stack(list(out.values())),torch.diag(torch.arange(2.,6.)))

    def test_transfer_excludes_target(self):
        bank = [dict(content=torch.tensor([1.,0.]),position=x,digit=x)
                for x in (torch.tensor([2.,0.]),torch.tensor([0.,1.]))]
        v = contrasts(bank,0,-1,1,torch.ones(2))
        torch.testing.assert_close(v['transfer'],torch.tensor([0.,-2.]))
        torch.testing.assert_close(v['random'].norm(),v['content'].norm())

    def test_neutral(self):
        tok = test_cut.TinyTokenizer()
        ids,p,q = trial(tok,['forest','piano'],-1,-1,None,'Neutral copy.')
        self.assertIn('Clue B: an instrument',tok.decode(ids[:p]))
        self.assertNotIn('remember',tok.decode(ids[:p]))
        self.assertEqual(tok.decode(ids[p:q]),'Neutral copy.')

    def test_zero_and_hooks(self):
        rows = experiment(self.model,test_cut.TinyTokenizer(),[['forest','piano'],['moon','snow']],
                          ['A short copy.'],scale=0)
        self.assertEqual(len(rows),8)
        for r in rows:
            for name,v in r['results'].items():
                self.assertEqual(v['delta'],0)
                if not name.startswith('open_'):
                    self.assertEqual(v['plus'],r['baseline'])
        self.assertIn('content minus unrelated',report(rows))
        handles = head_mask(self.model,[(0,1)],2,5)
        x = torch.ones(1,8,32)
        proj = self.model.model.layers[0].self_attn.o_proj
        y = proj(x)
        for handle in handles:
            handle.remove()
        x[:,2:5,8:16] = 0
        torch.testing.assert_close(y,proj(x))
        self.assertFalse(any(m._forward_pre_hooks for m in self.model.modules()))
