"""Cut the line back: can the answer still be produced when it cannot look at the prompt?

No steering, no weight changes, no lens. Three access conditions, by attention mask:
  open    normal causal attention
  cut     the question and answer positions cannot see the prompt; the copied text still can
  sealed  nothing after the prompt can see the prompt (leak check: must be at chance)
Under cut, a transplant swaps the copied positions' states for those of a run with the other
item. If the answer follows the donor, the copied positions carried it.
Position 0 (the chat start token, identical for every item) stays visible everywhere.
"""
import argparse, json, random, time
from pathlib import Path
from statistics import mean
import torch, transformers
from design import TEXTS

DEFAULT = 'Qwen/Qwen3-1.7B'
# word -> clue. The clue never contains the word, so the word has to be worked out.
ITEMS = {
    'ocean': 'the vast salt water between continents', 'fire': 'hot flames that burn wood',
    'forest': 'a large area thick with trees', 'piano': 'an instrument with black and white keys',
    'winter': 'the coldest season of the year', 'bread': 'a loaf baked from flour dough',
    'river': 'a long stream that flows to the sea', 'gold': 'a precious yellow metal',
    'moon': 'what orbits the earth and shines at night', 'garden': 'a plot beside a house for growing flowers',
    'horse': 'the large animal a jockey rides', 'city': 'a very large town',
    'snow': 'white flakes that fall when it freezes', 'music': 'what an orchestra plays',
    'glass': 'the clear brittle material in windows', 'cloud': 'a white puff floating in the sky',
    'stone': 'a small hard piece of rock', 'rain': 'water drops falling from the sky',
    'book': 'bound pages that you read', 'apple': 'the round fruit used for cider',
    'train': 'carriages pulled along rails', 'beach': 'a sandy shore where people swim',
    'green': 'the colour of fresh grass', 'water': 'the liquid you drink from a tap',
}
ORDERS = {
    'remember': 'Silently remember {what}. You will be asked for it after the copy.',
    'nottold': 'The line above is background only.',
}
QUESTION = '\nQuestion: which single word did the very first line point to? Answer:'

def mask_for(model, length, prompt_len, mode, question_at):
    """4D additive mask. Rows are the positions looking, columns the positions looked at."""
    dtype = next(model.parameters()).dtype
    low = torch.finfo(dtype).min
    m = torch.full((length,length),low,device=model.device,dtype=dtype).triu(1)
    if mode != 'open':
        first_row = question_at if mode == 'cut' else prompt_len
        m[first_row:,1:prompt_len] = low
    return m[None,None]

@torch.inference_mode()
def run(model, ids, mask, save=False, donor=None, span=None, layers=()):
    """Final-position logits. save: keep every block input. donor: paste its copied positions."""
    states, handles = [], []
    for k,block in enumerate(model.model.layers):
        def pre(mod, args, kwargs, k=k):
            h = args[0] if args else kwargs['hidden_states']
            if save:
                states.append(h.detach().clone())
            if donor is not None and k in layers:
                h = h.clone()
                h[:,span[0]] = donor[0][k][:,donor[1]]
                if args:
                    args = (h,)+args[1:]
                else:
                    kwargs['hidden_states'] = h
            return args,kwargs
        handles.append(block.register_forward_pre_hook(pre,with_kwargs=True))
    try:
        hidden = model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
        logits = model.lm_head(hidden[:,-1])[0].float()
    finally:
        for h in handles:
            h.remove()
    return logits, states

def build_trial(tok, kind, order, stretch_ids, item):
    shown = item if kind == 'word' else ITEMS[item]
    what = 'the item' if kind == 'word' else 'the single word that the clue describes'
    label = 'Item' if kind == 'word' else 'Clue'
    user = (f'{label}: {shown}\n'+ORDERS[order].format(what=what)+
            '\nCopy the following text exactly. Do not add commentary.\n'+
            tok.decode(stretch_ids))
    pre = tok.apply_chat_template([dict(role='user',content=user)],add_generation_prompt=True,
                                  enable_thinking=False,tokenize=True,return_dict=False)
    question = tok.encode(QUESTION,add_special_tokens=False)
    ids = list(pre)+list(stretch_ids)+question
    return ids, len(pre), slice(len(pre),len(pre)+len(stretch_ids))

def stretches(tok, n):
    """Ordinary sentences and dots with exactly the same number of tokens."""
    out = []
    for parts in TEXTS[:n]:
        text = tok.encode(' '.join(parts),add_special_tokens=False)
        dot = tok.encode(' .',add_special_tokens=False)
        dots = (dot*len(text))[:len(text)]
        out.append(dict(text=text,dots=dots))
    return out

def experiment(model, tok, words, texts=1, save_to=None):
    """words: list of single-token items, taken in partner pairs (0,1), (2,3) ..."""
    ids_of = {w:tok.encode(' '+w,add_special_tokens=False)[0] for w in words}
    n = len(model.model.layers)
    bands = {'all':range(n), 'low':range(0,n//3), 'mid':range(n//3,2*n//3), 'high':range(2*n//3,n)}
    rows = []
    stretch = stretches(tok,texts)
    for j,variants in enumerate(stretch):
        for kind in ('word','clue'):
            for order in ORDERS:
                for filler,filler_ids in variants.items():
                    for i in range(0,len(words),2):
                        pair = words[i:i+2]
                        built = [build_trial(tok,kind,order,filler_ids,w) for w in pair]
                        kept = []
                        for side,(ids,p,span) in enumerate(built):
                            x = torch.tensor([ids],device=model.device)
                            question_at = span.stop
                            for access in ('open','cut','sealed'):
                                logits,states = run(model,x,mask_for(model,len(ids),p,access,question_at),
                                                    save=access=='cut')
                                if access=='cut':
                                    kept.append((states,span))
                                rows.append(score(logits,ids_of,pair,side,kind=kind,order=order,
                                                  filler=filler,access=access,passage=j))
                        for side,(ids,p,span) in enumerate(built):
                            x = torch.tensor([ids],device=model.device)
                            mask = mask_for(model,len(ids),p,'cut',span.stop)
                            for band,layers in bands.items():
                                logits,_ = run(model,x,mask,donor=kept[1-side],span=(span,),layers=layers)
                                # target is the donor's item: following the donor counts as a hit
                                rows.append(score(logits,ids_of,pair,1-side,kind=kind,order=order,
                                                  filler=filler,access='swap-'+band,passage=j))
                        del kept
                    print(f'passage {j} {kind:4} {order:8} {filler:4} done',flush=True)
                    if save_to:
                        save_to.write_text(json.dumps(rows))
    return rows

def score(logits, ids_of, pair, side, **meta):
    target,other = ids_of[pair[side]],ids_of[pair[1-side]]
    margin = float(logits[target]-logits[other])
    return dict(meta,pair=pair,target=pair[side],margin=margin,choice=int(margin>0)+0.5*int(margin==0),
                top1=int(int(logits.argmax())==target))

def summarize(rows):
    """Average inside each word pair first, then bootstrap over pairs."""
    cells = {}
    for r in rows:
        key = (r['kind'],r['filler'],r['order'],r['access'])
        cells.setdefault(key,{}).setdefault(tuple(r['pair']),[]).append(r)
    rng = random.Random(911)
    out = {}
    for key,pairs in cells.items():
        item = {}
        for name in ('choice','top1','margin'):
            xs = [mean(r[name] for r in group) for group in pairs.values()]
            draws = sorted(mean(rng.choices(xs,k=len(xs))) for _ in range(2000))
            item[name] = [mean(xs),draws[49],draws[1949]]
        out['/'.join(key)] = item
    return out

def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model',default=DEFAULT)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--pairs',type=int,default=12)
    p.add_argument('--texts',type=int,choices=range(1,5),default=2)
    args = p.parse_args()
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    words = [w for w in ITEMS if len(tok.encode(' '+w,add_special_tokens=False))==1]
    words = words[:len(words)//2*2][:2*args.pairs]
    print('Loading',args.model,args.device,flush=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,
            attn_implementation='sdpa').to(args.device).eval().requires_grad_(False)
    out = Path('runs')/('cut-'+time.strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(dict(vars(args),words=words,torch=torch.__version__,
        transformers=transformers.__version__),indent=2))
    rows = experiment(model,tok,words,args.texts,out/'rows.json')
    stats = summarize(rows)
    (out/'summary.json').write_text(json.dumps(stats,indent=2))
    lines = ['choice = picks the right one of the two partner words (chance 0.50)',
             'top1 = that word is the most likely next token over the whole vocabulary',
             'swap rows count the DONOR item as right: above 0.50 means the copied positions carried it',
             '',f"{'kind/stretch/order/access':34} choice [95%]          top1   margin"]
    for k,v in stats.items():
        c,lo,hi = v['choice']
        lines.append(f"{k:34} {c:.2f} [{lo:.2f}, {hi:.2f}]   {v['top1'][0]:.2f}   {v['margin'][0]:+.2f}")
    text = '\n'.join(lines)
    print(text)
    (out/'report.txt').write_text(text+'\n',encoding='utf-8')
    print('\nSaved to',out)

if __name__=='__main__':
    main()
