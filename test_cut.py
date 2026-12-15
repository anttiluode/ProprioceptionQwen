import unittest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from cut import mask_for,run,experiment,summarize

class TinyTokenizer:
    def encode(self,s,**kwargs):
        if s.startswith(' ') and s[1:].isalpha():      # items are single tokens
            return [130+sum(s.encode())%100]
        return list(s.encode())
    def decode(self,x): return bytes(x).decode(errors='replace')
    def apply_chat_template(self,turns,**kwargs): return [1]+list(turns[0]['content'].encode())+[2,3]

class Cut(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(2)
        self.model = Qwen3ForCausalLM(Qwen3Config(vocab_size=256,hidden_size=32,intermediate_size=48,
            num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
            attn_implementation='sdpa')).eval().requires_grad_(False)
        # prompt = positions 0..5, copied text 6..10, question 11..13
        self.a = torch.tensor([[1,10,11,12,13,14, 40,41,42,43,44, 60,61,62]])
        self.b = self.a.clone()
        self.b[0,1:6] = torch.tensor([90,91,92,93,94])

    def logits(self,x,mode,**kwargs):
        return run(self.model,x,mask_for(self.model,x.shape[1],6,mode,11),**kwargs)

    def test_open_mask_changes_nothing(self):
        with torch.inference_mode():
            plain = self.model(self.a,use_cache=False).logits[0,-1]
        torch.testing.assert_close(self.logits(self.a,'open')[0],plain)

    def test_sealed_cannot_see_the_prompt(self):
        torch.testing.assert_close(self.logits(self.a,'sealed')[0],self.logits(self.b,'sealed')[0])

    def test_cut_still_reaches_the_prompt_through_the_copy(self):
        self.assertFalse(torch.allclose(self.logits(self.a,'cut')[0],self.logits(self.b,'cut')[0]))

    def test_full_transplant_reproduces_the_donor(self):
        donor,states = self.logits(self.b,'cut',save=True)
        span = slice(6,11)
        got,_ = self.logits(self.a,'cut',donor=(states,span),span=(span,),layers=range(3))
        torch.testing.assert_close(got,donor)
        self.assertFalse(any(m._forward_pre_hooks for m in self.model.model.layers))

    def test_pipeline(self):
        rows = experiment(self.model,TinyTokenizer(),['ocean','fire'],1)
        stats = summarize(rows)
        self.assertEqual(len(stats),2*2*2*7)
        for key,value in stats.items():
            if key.endswith('sealed') and key.startswith('word'):
                self.assertAlmostEqual(value['choice'][0],0.5)

if __name__=='__main__':
    unittest.main()
