"""Hand the faint trace back: can the carried state serve as a memory if it is turned up?

Same prompts and cut mask as choose.py (clues only). For each sentence, the average copied-position
state over all OTHER word pairs is the baseline; what is left is this prompt's trace.
The two test words never enter their own baseline, and nothing says which word is right.

  loud-A   copied positions = baseline + A * trace          (A=1 is exactly the plain cut)
  slot-B   add B * (trace averaged over the copy) to the question positions at one layer

Fixed before any run: the setting is chosen on sentences 1-4 by `choice`, then judged on 5-8.
  better than plain cut : higher choice in all four of sentences 5-8
  a usable memory       : also choice >= 0.75 and the named word is the top token in >= 10%
"""
import argparse, json, random, time
from pathlib import Path
from statistics import mean
import torch, transformers
from choose import SENTENCES, build_trial
from cut import DEFAULT, ITEMS, mask_for, run

LOUD = (1,2,4,8,16)
SLOT = (4,16,64)

@torch.inference_mode()
def add_at(model, ids, mask, layer, where, vector):
    """Final logits with `vector` added to the input of one block at the positions `where`."""
    def pre(mod, args, kwargs):
        h = (args[0] if args else kwargs['hidden_states']).clone()
        h[:,where] += vector.to(h.dtype)
        if args:
            args = (h,)+args[1:]
        else:
            kwargs['hidden_states'] = h
        return args,kwargs
    handle = model.model.layers[layer].register_forward_pre_hook(pre,with_kwargs=True)
    try:
        return run(model,ids,mask)[0]
    finally:
        handle.remove()

def experiment(model, tok, words, sentences=8, loud=LOUD, slot=SLOT, save_to=None):
    ids_of = {w:tok.encode(' '+w,add_special_tokens=False)[0] for w in words}
    n = len(model.model.layers)
    layer = 2*n//3
    pairs = [words[i:i+2] for i in range(0,len(words),2)]
    rows = []
    for j,sentence in enumerate(SENTENCES[:sentences]):
        text_ids = tok.encode(sentence,add_special_tokens=False)
        trials = []
        for pair in pairs:
            for swapped in (False,True):
                first,second = pair[::-1] if swapped else pair
                for chosen in (1,2):
                    ids,p,q = build_trial(tok,'clue',first,second,chosen,text_ids)
                    x = torch.tensor([ids],device=model.device)
                    mask = mask_for(model,len(ids),p,'cut',q)
                    _,states = run(model,x,mask,save=True)
                    span = slice(p,q)
                    trials.append(dict(pair=pair,swapped=swapped,chosen=chosen,x=x,p=p,q=q,
                        named=(first,second)[chosen-1],other=(second,first)[chosen-1],
                        states=[s[:,span].clone() for s in states]))
                    del states
        total = [sum(t['states'][k].float() for t in trials) for k in range(n)]
        for pair in pairs:
            mine = [t for t in trials if t['pair']==pair]
            count = len(trials)-len(mine)
            base = [(total[k]-sum(t['states'][k].float() for t in mine))/count for k in range(n)]
            for t in mine:
                mask = mask_for(model,len(t['x'][0]),t['p'],'cut',t['q'])
                trace = [t['states'][k].float()-base[k] for k in range(n)]
                outputs = {}
                for a in loud:
                    states = [(base[k]+a*trace[k]).to(t['states'][k].dtype) for k in range(n)]
                    outputs[f'loud-{a}'] = run(model,t['x'],mask,donor=(states,slice(None)),
                        span=(slice(t['p'],t['q']),),layers=range(n))[0]
                pooled = trace[layer].mean(1,keepdim=True)
                for b in slot:
                    outputs[f'slot-{b}'] = add_at(model,t['x'],mask,layer,slice(t['q'],None),b*pooled)
                for setting,logits in outputs.items():
                    named,other = ids_of[t['named']],ids_of[t['other']]
                    margin = float(logits[named]-logits[other])
                    best = int(logits.argmax())
                    rows.append(dict(setting=setting,passage=j,pair=pair,swapped=t['swapped'],
                        chosen=t['chosen'],named=t['named'],margin=margin,
                        choice=float(margin>0)+.5*(margin==0),top1=int(best==named),
                        rank=int((logits>logits[named]).sum())+1,top=tok.decode([best])))
        print(f'sentence {j+1}/{sentences} done',flush=True)
        if save_to:
            save_to.write_text(json.dumps(rows))
    return rows

def average(rows, key):
    return mean(r[key] for r in rows)

def report(rows):
    settings = list(dict.fromkeys(r['setting'] for r in rows))
    passages = sorted({r['passage'] for r in rows})
    half = len(passages)//2
    dev = set(passages[:half]) or set(passages)
    test = [j for j in passages if j not in dev] or passages
    cell = lambda s,js: [r for r in rows if r['setting']==s and r['passage'] in js]
    lines = ['choice: named word over the other one (0.50 = chance); top1: named word is the next token',
             'rank: median place of the named word in the whole vocabulary (1 = said it)','',
             f"{'setting':10} {'choose on 1st half':>18}   | 2nd half: choice  top1  rank"]
    for s in settings:
        d,t = cell(s,dev),cell(s,set(test))
        rank = sorted(r['rank'] for r in t)[len(t)//2]
        lines.append(f"{s:10} {average(d,'choice'):18.3f}   |          {average(t,'choice'):6.3f}  "
                     f"{average(t,'top1'):.3f}  {rank}")
    pick = max(settings,key=lambda s: average(cell(s,dev),'choice'))
    wins = sum(average(cell(pick,{j}),'choice')>average(cell('loud-1',{j}),'choice') for j in test)
    got = cell(pick,set(test))
    groups = {}
    for r in got:
        groups.setdefault(tuple(r['pair']),[]).append(r['choice'])
    xs = [mean(v) for v in groups.values()]
    rng = random.Random(58)
    draws = sorted(mean(rng.choices(xs,k=len(xs))) for _ in range(2000))
    lines += ['',f'chosen setting: {pick}',
        f"2nd half choice {average(got,'choice'):.3f} [{draws[49]:.3f}, {draws[1949]:.3f}], "
        f"plain cut {average(cell('loud-1',set(test)),'choice'):.3f}, "
        f'higher in {wins}/{len(test)} sentences',
        f"named word is the top token: {average(got,'top1'):.3f}"]
    top = {}
    for r in got:
        top[r['top']] = top.get(r['top'],0)+1
    lines.append('most common top tokens: '+', '.join(
        f'{k!r} x{v}' for k,v in sorted(top.items(),key=lambda kv:-kv[1])[:6]))
    return '\n'.join(lines)

def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model',default=DEFAULT)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--pairs',type=int,default=12)
    p.add_argument('--sentences',type=int,choices=range(2,9),default=8)
    args = p.parse_args()
    if args.pairs<2:
        p.error('need at least two pairs for a baseline')
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    words = [w for w in ITEMS if len(tok.encode(' '+w,add_special_tokens=False))==1]
    words = words[:len(words)//2*2][:2*args.pairs]
    print('Loading',args.model,args.device,flush=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,
            attn_implementation='sdpa').to(args.device).eval().requires_grad_(False)
    out = Path('runs')/('carry-'+time.strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(dict(vars(args),words=words,torch=torch.__version__,
        transformers=transformers.__version__),indent=2))
    rows = experiment(model,tok,words,args.sentences,save_to=out/'rows.json')
    text = report(rows)
    print(text)
    (out/'report.txt').write_text(text+'\n',encoding='utf-8')
    print('\nSaved to',out)

if __name__=='__main__':
    main()
