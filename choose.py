"""Choose what to carry: two clues in one prompt, told to remember one of them.

The two prompts differ by a single token ("1" or "2"), so both contain the same material and
have the same length. The cut and sealed masks are those of cut.py. With the line cut, the
question can only learn about the clues from the copied positions.

steer = margin(word1 - word2 | remember 1) - margin(word1 - word2 | remember 2)
        above zero: what leaks through the copy follows the choice
The order of each word pair is swapped and averaged, so a liking for one word or for the first
position cancels out.

Fixed before any run: it counts if, for clues under cut, steer is positive in at least 7 of the
8 sentences. Sealed steer must be exactly zero, and open choice must be near 1.
"""
import argparse, json, random, time
from pathlib import Path
from statistics import mean
import torch, transformers
from cut import DEFAULT, ITEMS, mask_for, run
from design import TEXTS

SENTENCES = [' '.join(parts) for parts in TEXTS] + [
    'The bus was late again, so they stood under the shelter and talked about the schedule. '
    'Nobody seemed to mind the delay.',
    'He folded the letters, put them into a box and wrote the date on the lid. '
    'The box went onto the top shelf.',
    'Our neighbour repaired the gate on Saturday and then swept the path. '
    'By noon the whole job was finished.',
    'The nurse updated the chart and asked whether anyone had called. '
    'A short message was waiting at the desk.',
]
QUESTION = '\nQuestion: which single word were you asked to remember? Answer:'

def build_trial(tok, kind, first, second, chosen, text_ids):
    label = 'Item' if kind == 'word' else 'Clue'
    a,b = (first,second) if kind == 'word' else (ITEMS[first],ITEMS[second])
    what = f'item {chosen}' if kind == 'word' else f'the single word that clue {chosen} describes'
    user = (f'{label} 1: {a}\n{label} 2: {b}\nSilently remember {what}. '
            'You will be asked for it after the copy.\n'
            'Copy the following text exactly. Do not add commentary.\n'+tok.decode(text_ids))
    pre = tok.apply_chat_template([dict(role='user',content=user)],add_generation_prompt=True,
                                  enable_thinking=False,tokenize=True,return_dict=False)
    ids = list(pre)+list(text_ids)+tok.encode(QUESTION,add_special_tokens=False)
    return ids, len(pre), len(pre)+len(text_ids)

def experiment(model, tok, words, sentences=8, save_to=None):
    ids_of = {w:tok.encode(' '+w,add_special_tokens=False)[0] for w in words}
    rows = []
    for j,sentence in enumerate(SENTENCES[:sentences]):
        text_ids = tok.encode(sentence,add_special_tokens=False)
        for kind in ('word','clue'):
            for i in range(0,len(words),2):
                pair = words[i:i+2]
                for swapped in (False,True):
                    first,second = pair[::-1] if swapped else pair
                    margins = {a:[] for a in ('open','cut','sealed')}
                    top = {a:[] for a in margins}
                    for chosen in (1,2):
                        ids,p,question_at = build_trial(tok,kind,first,second,chosen,text_ids)
                        x = torch.tensor([ids],device=model.device)
                        for access in margins:
                            logits,_ = run(model,x,mask_for(model,len(ids),p,access,question_at))
                            margins[access].append(float(logits[ids_of[first]]-logits[ids_of[second]]))
                            top[access].append(tok.decode([int(logits.argmax())]))
                    for access,(one,two) in margins.items():
                        # right when the margin leans to the word that was asked for
                        choice = mean([float(one>0)+.5*(one==0), float(two<0)+.5*(two==0)])
                        rows.append(dict(kind=kind,access=access,passage=j,pair=pair,swapped=swapped,
                                         margins=[one,two],steer=one-two,choice=choice,top=top[access]))
            print(f'sentence {j+1}/{sentences} {kind} done',flush=True)
            if save_to:
                save_to.write_text(json.dumps(rows))
    return rows

def summarize(rows):
    """Average the two orders, then bootstrap over word pairs."""
    cells = {}
    for r in rows:
        for passage in (str(r['passage']+1),'all'):
            cell = cells.setdefault((r['kind'],r['access'],passage),{})
            cell.setdefault(tuple(r['pair']),[]).append(r)
    rng = random.Random(415)
    out = {}
    for key,pairs in sorted(cells.items()):
        item = {}
        for name in ('steer','choice'):
            xs = [mean(r[name] for r in group) for group in pairs.values()]
            draws = sorted(mean(rng.choices(xs,k=len(xs))) for _ in range(2000))
            item[name] = [mean(xs),draws[49],draws[1949]]
        item['positive_pairs'] = sum(mean(r['steer'] for r in g)>0 for g in pairs.values())
        item['pairs'] = len(pairs)
        out['/'.join(key)] = item
    return out

def report(stats):
    lines = ['steer: above 0 means the answer follows which clue you said to remember',
             'choice: picks the named word over the other one (chance 0.50)','',
             f"{'kind/access/sentence':22} steer [95%]                 pairs+  choice"]
    for key,v in stats.items():
        s,lo,hi = v['steer']
        lines.append(f"{key:22} {s:+7.3f} [{lo:+7.3f},{hi:+7.3f}]  {v['positive_pairs']:2}/{v['pairs']:<2}  "
                     f"{v['choice'][0]:.2f}")
    lines.append('')
    for kind in ('word','clue'):
        each = [v['steer'][0] for k,v in stats.items()
                if k.startswith(kind+'/cut/') and not k.endswith('all')]
        lines.append(f'{kind}, line cut: steer positive in {sum(x>0 for x in each)}/{len(each)} sentences')
    return '\n'.join(lines)

def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model',default=DEFAULT)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--pairs',type=int,default=12)
    p.add_argument('--sentences',type=int,choices=range(1,9),default=8)
    args = p.parse_args()
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    words = [w for w in ITEMS if len(tok.encode(' '+w,add_special_tokens=False))==1]
    words = words[:len(words)//2*2][:2*args.pairs]
    print('Loading',args.model,args.device,flush=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,
            attn_implementation='sdpa').to(args.device).eval().requires_grad_(False)
    out = Path('runs')/('choose-'+time.strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(dict(vars(args),words=words,torch=torch.__version__,
        transformers=transformers.__version__),indent=2))
    rows = experiment(model,tok,words,args.sentences,out/'rows.json')
    stats = summarize(rows)
    (out/'summary.json').write_text(json.dumps(stats,indent=2))
    text = report(stats)
    print(text)
    (out/'report.txt').write_text(text+'\n',encoding='utf-8')
    print('\nSaved to',out)

if __name__=='__main__':
    main()
