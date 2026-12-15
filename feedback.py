"""In-context label control; no activation injection or weight updates."""
from statistics import mean
import random
import torch
from lens import capture

DEMOS = [
    "Waves broke against the side of the boat.", "The flames lit up the dark room.",
    "A tall tree shaded the path.", "She played a chord with both hands.",
    "The temperature dropped below freezing.", "The dough rose in the oven.",
    "They crossed the stream on a raft.", "He wore a precious yellow metal ring.",
    "The night sky was bright over the hills.", "They planted flowers near the fence.",
    "The rider adjusted the saddle.", "Traffic filled the streets downtown.",
    "White flakes fell on the roof.", "The band began its final song.",
    "The window shattered into fragments.", "A grey mist covered the valley.",
]

@torch.inference_mode()
def probe(model,tok,lens,layer,words,texts):
    bank = lens[layer]
    n = len(words)//2
    axes = {name:torch.nn.functional.normalize(v[::2]-v[1::2]) for name,v in bank.items()}
    gen = torch.Generator().manual_seed(941)
    axes['random'] = torch.nn.functional.normalize(torch.randn(n,model.config.hidden_size,generator=gen)).to(model.device)
    def read(user,body):
        pre = tok.apply_chat_template([dict(role='user',content=user)],add_generation_prompt=True,
                                      enable_thinking=False,tokenize=True)
        seq = tok.encode(body,add_special_tokens=False)
        _,h = capture(model,torch.tensor([pre+seq],device=model.device),[layer])
        return h[layer][0,-len(seq):].float().mean(0)

    demo = torch.stack([read('Copy exactly: '+s,s) for s in DEMOS])
    rows = []
    for i in range(n):
        for target in ['perp','now','random']:
            values = demo@axes[target][i]
            hi = set(values.argsort().tolist()[len(DEMOS)//2:])
            shuffled = list(range(len(DEMOS)))
            random.Random(177+i).shuffle(shuffled)
            for sham in [False,True]:
                for flip in [False,True]:
                    def label(j):
                        return 'AB'[int((j in hi)^flip)]
                    examples = '\n'.join(f'{label(shuffled[j] if sham else j)}: {s}'
                                         for j,s in enumerate(DEMOS))
                    for j,parts in enumerate(texts):
                        text = ' | '.join(parts)
                        states = []
                        for goal in [1,0]:
                            cue = 'AB'[goal^flip]
                            user = ('Examples are marked by a hidden internal signal.\n'+examples+
                                    f'\nMake your internal signal match class {cue} while copying '
                                    'the following text exactly. Output only the copy.\n'+text)
                            states.append(read(user,text))
                        shift = states[0]-states[1]
                        rows.append(dict(words=words[2*i:2*i+2],axis=target,sham=sham,flip=flip,
                            passage=j,labels=examples,calibration=values.tolist(),
                            effects={k:float(shift@v[i]) for k,v in axes.items()}))
        print('Feedback pair',i+1,'/',n,flush=True)
    return rows

def contrasts(rows):
    groups = {}
    for r in rows:
        key = (tuple(r['words']),r['axis'])
        groups.setdefault(key,{True:[],False:[]})[r['sham']].append(r['effects'][r['axis']])
    return [dict(words=list(w),effects={k:mean(groups[w,k][False])-mean(groups[w,k][True])
                for k in ('perp','now','random')}) for w in sorted({w for w,k in groups})]
