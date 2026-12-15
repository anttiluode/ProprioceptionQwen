import unittest, tempfile
from pathlib import Path
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from lens import build
from run import measure
from design import TEXTS,summarize,effects

class TinyTokenizer:
    def encode(self,s,**kwargs): return list(s.encode())
    def decode(self,x): return bytes(x).decode()
    def apply_chat_template(self,turns,**kwargs): return self.encode(turns[0]['content']+'\nReply:')

class Probe(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        torch.set_num_threads(2)
        self.model = Qwen3ForCausalLM(Qwen3Config(vocab_size=256,hidden_size=32,
            intermediate_size=48,num_hidden_layers=3,num_attention_heads=4,
            num_key_value_heads=2,head_dim=8)).eval().requires_grad_(False)

    def test_pipeline(self):
        tok = TinyTokenizer()
        lens = build(self.model,tok.encode,[97,98],[1,2],contexts=1)
        for bank in lens.values():
            self.assertLess(float((bank['now']*bank['perp']).sum(-1).abs().max()),1e-5)
        with torch.inference_mode():
            row = measure(self.model,tok,lens,[' a',' b'],[0,1],[97,98],TEXTS[0])
        self.assertEqual(len(row['trace']),13)
        for trial in row['trace'].values():
            self.assertEqual(len(trial['native']),len(row['tail']))
        self.assertEqual(summarize([row,row])['timing/native']['pairs'],1)
        self.assertFalse(any(m._forward_hooks for m in self.model.model.layers))

    def test_slices(self):
        j = torch.randn(1,6,32,32)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'s.pt'
            torch.save(dict(layers=[1],nA=2,nB=1,JwA=j,JwB=j),path)
            got = build(self.model,None,[97,98],[1],path)[1]
            u = self.model.lm_head.weight[[97,98]]*self.model.model.norm.weight
            torch.testing.assert_close(got['full'],torch.nn.functional.normalize(u@j[0].sum(0)))

    def test_sign(self):
        s = {m:{'a':[0,0,0]} for m in ['mention','focus','release','early','late','ignore']}
        s['early']['a'][0]=2
        s['late']['a'][1]=2
        self.assertEqual(effects(s)['timing/a'],2)

    def test_blind_labels(self):
        from feedback import probe,contrasts
        tok = TinyTokenizer()
        lens = build(self.model,tok.encode,[97,98],[1],contexts=1)
        rows = probe(self.model,tok,lens,1,[' a',' b'],TEXTS[:1])
        self.assertEqual(len(rows),12)
        self.assertEqual(len(contrasts(rows)),1)
        self.assertEqual(rows[0]['labels'].count('A: '),8)
        self.assertNotEqual(rows[0]['labels'],rows[1]['labels'])
