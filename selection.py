"""Selection transfer in a frozen Qwen. See SELECTION.md for the fixed comparisons."""
import argparse
import json
import random
import time
from pathlib import Path
from statistics import mean

import torch
import transformers
from carry import add_at
from choose import QUESTION, SENTENCES
from cut import DEFAULT, ITEMS, mask_for, run

# Signs: canonical word first vs second; low label first vs second.
ORDERS = ((1,1),(1,-1),(-1,1),(-1,-1))
RELAY = [(18,12),(17,6),(15,8),(10,6),(24,2),(14,4),(16,5),(19,6)]


def trial(tok, pair, order, labels, cue, text):
    first, second = pair[::order]
    keys = ('AB' if cue is None else '12')[::labels]
    task = ('Keep both clues available. Neither is preferred.' if cue is None else
            f'Silently remember the single word that clue {keys[cue]} describes.')
    user = (f'Clue {keys[0]}: {ITEMS[first]}\nClue {keys[1]}: {ITEMS[second]}\n'
            f'{task} You will be asked after the copy.\n'
            'Copy the following text exactly. Do not add commentary.\n'+text)
    pre = list(tok.apply_chat_template([dict(role='user',content=user)],
               add_generation_prompt=True,enable_thinking=False,tokenize=True,return_dict=False))
    body = tok.encode(text,add_special_tokens=False)
    return pre+body+tok.encode(QUESTION,add_special_tokens=False),len(pre),len(pre)+len(body)


def axes(ds):
    # ds[(o,l)] is first position minus second, regardless of label or identity.
    return {name:sum(sign(o,l)*ds[o,l] for o,l in ORDERS)/4
            for name,sign in [('position',lambda o,l:1),('content',lambda o,l:o),
                              ('digit',lambda o,l:l),('interaction',lambda o,l:o*l)]}


def matched(x, ref):
    return x*(ref.norm()/x.norm().clamp_min(1e-12))


def head_mask(model, heads, p, q):
    handles = []
    for layer,head in heads:
        block = model.model.layers[layer]
        width = block.self_attn.o_proj.in_features//model.config.num_attention_heads
        def zero(mod,args,head=head,width=width):
            y = args[0].clone()
            y[:,p:q,head*width:(head+1)*width] = 0
            return (y,)+args[1:]
        handles.append(block.self_attn.o_proj.register_forward_pre_hook(zero))
    return handles


def donor(model,tok,pair,text,layer,read_layers,heads=()):
    diffs = {k:{} for k in read_layers}
    checks = []
    ids = [tok.encode(' '+w,add_special_tokens=False)[0] for w in pair]
    for o,l in ORDERS:
        a,b = [trial(tok,pair,o,l,c,text) for c in (0,1)]
        if a[1:]!=b[1:] or sum(x!=y for x,y in zip(a[0],b[0]))!=1:
            raise ValueError('Donors must differ by exactly one token')
        pooled = []
        for cue,(seq,p,q) in enumerate((a,b)):
            x = torch.tensor([seq],device=model.device)
            handles = head_mask(model,heads,p,q)
            try:
                logits,h = run(model,x,mask_for(model,len(seq),p,'cut',q),save=True)
                pooled.append({k:h[k][0,p:q].float().mean(0) for k in read_layers})
                del h
            finally:
                for hook in handles:
                    hook.remove()
            margin = float(logits[ids[0]]-logits[ids[1]])
            checks.append(dict(order=o,labels=l,cue=cue,cut=margin*o*(1-2*cue)))
            if not heads:
                logits,_ = run(model,x,mask_for(model,len(seq),p,'open',q))
                checks[-1]['open'] = float(logits[ids[0]]-logits[ids[1]])*o*(1-2*cue)
        for k in read_layers:
            diffs[k][o,l] = pooled[0][k]-pooled[1][k]
    return {k:axes(d) for k,d in diffs.items()},checks,diffs[layer]


def score(logits,ids,tok):
    best = int(logits.argmax())
    return dict(margin=float(logits[ids[0]]-logits[ids[1]]),
                top=tok.decode([best]),top_id=best,
                ranks=[1+int((logits>logits[i]).sum()) for i in ids])


def contrasts(bank,i,o,l,noise):
    mine = bank[i]
    other = bank[(i+1)%len(bank)]
    common = torch.stack([x['position'] for j,x in enumerate(bank) if i!=j]).mean(0)
    c = mine['content']
    return dict(content=c, position=o*mine['position'],
                unrelated=matched(other['content'],c),
                random=matched(noise,c), digit=o*l*mine['digit'],
                transfer=o*matched(common,mine['position']),
                transfer_random=o*matched(noise,mine['position']))


@torch.inference_mode()
def experiment(model,tok,pairs,texts,scale=16,layer=None,relay=False,lenses=None,save=None):
    layer = 2*len(model.model.layers)//3 if layer is None else layer
    if len(pairs)<2 or len(set(sum([list(p) for p in pairs],[])))!=2*len(pairs):
        raise ValueError('Use at least two disjoint word pairs')
    if relay and (len(model.model.layers)!=28 or model.config.num_attention_heads!=16):
        raise ValueError('Relay indices are specific to Qwen3-1.7B')
    rng = torch.Generator().manual_seed(4107)
    arms = {}
    if relay:
        # Only strictly upstream heads can change a block-input trace.
        arms['relay_off'] = [(k,h) for k,h in RELAY if k<layer]
        rr = random.Random(211)
        for j in range(3):
            arms[f'random_heads_{j}'] = [(k,rr.choice([a for a in range(16) if a!=h]))
                                         for k,h in arms['relay_off']]
    rows = []
    for j,text in enumerate(texts):
        bank,extras = [],[]
        for i,pair in enumerate(pairs):
            d,checks,raw = donor(model,tok,pair,text,layer,sorted({layer,*(lenses or {})}))
            bank.append(d[layer])
            diag = {}
            for k,vecs in (lenses or {}).items():
                for name,v in vecs.items():
                    axis = v[2*i]-v[2*i+1]
                    diag[f'L{k}/{name}'] = float(torch.nn.functional.cosine_similarity(
                        axis,d[k]['content'],dim=0))
            ablated = {name:donor(model,tok,pair,text,layer,[layer],heads)[0][layer]['content']
                       for name,heads in arms.items()}
            extras.append((checks,raw,diag,ablated))
        for i,pair in enumerate(pairs):
            ids = [tok.encode(' '+w,add_special_tokens=False)[0] for w in pair]
            checks,raw,diag,ablated = extras[i]
            noise = torch.randn(bank[i]['content'].shape,generator=rng).to(model.device)
            for o,l in ORDERS:
                seq,p,q = trial(tok,pair,o,l,None,text)
                x = torch.tensor([seq],device=model.device)
                mask = mask_for(model,len(seq),p,'cut',q)
                baseline = score(run(model,x,mask)[0],ids,tok)
                vectors = contrasts(bank,i,o,l,noise)
                vectors['raw'] = o*raw[o,l]
                vectors.update(ablated)
                vectors.update(open_transfer=vectors['transfer'],open_random=vectors['transfer_random'])
                results = {}
                for name,v in vectors.items():
                    route = mask_for(model,len(seq),p,'open',q) if name.startswith('open_') else mask
                    plus,minus = [score(add_at(model,x,route,layer,slice(q,None),s*scale*v),
                                        ids,tok) for s in (1,-1)]
                    results[name] = dict(plus=plus,minus=minus,norm=float(v.norm()),
                                         delta=(plus['margin']-minus['margin'])/2)
                rows.append(dict(passage=j,pair=pair,order=o,labels=l,baseline=baseline,
                                 checks=checks if (o,l)==(1,1) else [],alignment=diag,
                                 results=results))
        if save:
            save.write_text(json.dumps(rows),encoding='utf-8')
        print('Sentence',j+1,'/',len(texts),flush=True)
    return rows


def hit(m):
    return float(m>0)+0.5*(m==0)


def report(rows):
    pairs = sorted(set(tuple(r['pair']) for r in rows))
    passages = sorted(set(r['passage'] for r in rows))
    checks = [c for r in rows for c in r['checks']]
    lines = [f'{len(pairs)} pairs, {len(passages)} passages; repeated orders are not independent.',
             'Donor preference by digit layout (open / cut):']
    for l in (1,-1):
        lines.append(('12' if l==1 else '21')+': '+' / '.join(
            f"{mean(hit(c[k]) for c in checks if c['labels']==l):.3f}" for k in ('open','cut')))
    lines.append('arm                 half-shift    choice   both   positive pairs / passages')
    def split(f):
        return ([mean(f(r) for r in rows if tuple(r['pair'])==p) for p in pairs],
                [mean(f(r) for r in rows if r['passage']==j) for j in passages])
    def counts(a,b):
        return f'{sum(x>0 for x in a)}/{len(a)} pairs, {sum(x>0 for x in b)}/{len(b)} passages'
    for name in rows[0]['results']:
        a,b = split(lambda r:r['results'][name]['delta'])
        vals = [(r['results'][name]['plus']['margin'],-r['results'][name]['minus']['margin'])
                for r in rows]
        lines.append(f'{name:20} {mean(a):+.5f}   {mean(hit(x) for v in vals for x in v):.3f}'
                     f'    {mean(min(v)>0 for v in vals):.3f}   '+counts(a,b))
    lines.append('Paired half-shift advantages (not tests of significance):')
    tests = [('content','random'),('content','unrelated'),('transfer','transfer_random'),
             ('open_transfer','open_random')]
    if 'relay_off' in rows[0]['results']:
        tests += [(f'random_heads_{j}','relay_off') for j in range(3)]
    for left,right in tests:
        a,b = split(lambda r:r['results'][left]['delta']-r['results'][right]['delta'])
        lines.append(f'{left} minus {right}: {mean(a):+.5f}  '+counts(a,b))
    for k in rows[0]['alignment']:
        a,b = split(lambda r:r['alignment'][k])
        lines.append(f'Content cosine {k}: {mean(a):+.5f}  '+counts(a,b))
    lines.append('choice compares TWO words only. both requires correct preference in both signs.')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs',type=int,choices=range(2,13),default=12)
    p.add_argument('--sentences',type=int,choices=range(1,9),default=8)
    p.add_argument('--model',default=DEFAULT)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--relay',action='store_true')
    p.add_argument('--slices',type=Path)
    p.add_argument('--scale',type=float,default=16)
    args = p.parse_args()
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    enc = lambda s:tok.encode(s,add_special_tokens=False)
    words = [w for w in ITEMS if len(enc(' '+w))==1][:2*args.pairs]
    ids = [enc(' '+w)[0] for w in words]
    if len(set(ids))!=2*args.pairs:
        p.error('Not enough distinct one-token targets')
    pairs = [words[i:i+2] for i in range(0,len(words),2)]
    print('Loading',args.model,args.device,flush=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,
        attn_implementation='sdpa').to(args.device).eval().requires_grad_(False)
    lenses = None
    if args.slices:
        from lens import build
        lenses = build(model,enc,ids,[9,15],args.slices)
    out = Path('runs')/time.strftime('selection-%Y%m%d-%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    config = dict(vars(args),words=words,ids=ids,block=2*len(model.model.layers)//3,
                  torch=torch.__version__,transformers=transformers.__version__,
                  revision=getattr(model.config,'_commit_hash',None))
    (out/'config.json').write_text(json.dumps(config,default=str,indent=2))
    print(out,flush=True)
    rows = experiment(model,tok,pairs,SENTENCES[:args.sentences],args.scale,
                      relay=args.relay,lenses=lenses,save=out/'rows.json')
    result = report(rows)
    print(result)
    (out/'report.txt').write_text(result+'\n',encoding='utf-8')

if __name__=='__main__':
    main()
