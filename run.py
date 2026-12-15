"""Measure instructed workspace modulation, never inject a steering vector."""
import argparse, json, time
from pathlib import Path
import torch, transformers
from design import hits, WORDS,TEXTS,TASKS,prompt,effects,summarize
from lens import capture, build

DEFAULT = 'Qwen/Qwen3-1.7B'
SLICES = Path('../OffsetResolvedJspaceLens/runs/Qwen3-1.7B/slices.pt')

def measure(model, tok, lens, words, idx, ids, passage):
    enc = lambda s: tok.encode(s,add_special_tokens=False)
    chunks = [passage[0], ' |', ' '+passage[1], '\nAnswer:']
    body = ''.join(chunks)
    a,bar,b,end = map(enc,chunks)
    tail = a+bar+b+end
    assert tok.decode(tail)==body
    windows = [slice(0,len(a)),slice(len(a)+len(bar),-len(end)),slice(-1,None)]
    pair = [ids[i] for i in idx]
    raw = {}
    scores = {}
    for mode in [*TASKS,'neutral']:
        trials = []
        for cue in range(1 if mode=='neutral' else 2):
            user = prompt(words,mode,cue,body)
            pre = tok.apply_chat_template([dict(role='user',content=user)],
                    add_generation_prompt=True,enable_thinking=False,tokenize=True)
            x = torch.tensor([pre+tail],device=model.device)
            last,h = capture(model,x,list(lens))
            trace = {}
            for k,bank in lens.items():
                state = h[k][0,-len(tail):].float()
                for name,vec in bank.items():
                    trace[f'L{k}/{name}'] = state@(vec[idx[0]]-vec[idx[1]])
            final = last[0,-len(tail):]
            logits = final.float()@model.lm_head.weight[pair].float().T
            trace['native'] = logits[:,0]-logits[:,1]
            record = {key:v.tolist() for key,v in trace.items()}
            record['boundary_top_id'] = int(model.lm_head(final[-1]).argmax())
            record['prefix_length'] = len(pre)
            raw[f'{mode}/{cue}'] = record
            trials.append({key:[float(v[w].mean()) for w in windows] for key,v in trace.items()})
        if mode!='neutral':
            scores[mode] = {key:[(a-b)/2 for a,b in zip(trials[0][key],trials[1][key])]
                            for key in trials[0]}
    return dict(words=words,tail=tail,trace=raw,scores=scores,effects=effects(scores))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default=DEFAULT)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--pairs',type=int,default=8)
    p.add_argument('--texts',type=int,default=2)
    p.add_argument('--layers',type=int,nargs='+',default=[9,15])
    p.add_argument('--slices',type=Path)
    p.add_argument('--local-lens',action='store_true')
    p.add_argument('--contexts',type=int,choices=range(1,5),default=4)
    p.add_argument('--out',type=Path)
    p.add_argument('--feedback',action='store_true',help='also run the blinded label experiment')
    p.add_argument('--feedback-layer',type=int,default=15)
    args = p.parse_args()
    if args.feedback and args.feedback_layer not in args.layers: p.error('feedback depth must be measured')
    if not 1<=args.texts<=4 or args.pairs<1: p.error('Need 1–4 texts and at least one pair')
    if args.slices and args.local_lens: p.error('choose one lens source')
    path = args.slices or (SLICES if args.model==DEFAULT and SLICES.exists() and not args.local_lens else None)
    if path and not path.is_file(): p.error('Missing slices file')
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    enc = lambda s: tok.encode(s,add_special_tokens=False)
    words = [' '+w for w in WORDS if len(enc(' '+w))==1][:2*args.pairs]
    if len(words)!=2*args.pairs: p.error('not enough single-token targets')
    ids = [enc(w)[0] for w in words]
    print('Loading',args.model,args.device,'lens:',path or 'local VJP',flush=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,
            attn_implementation='sdpa').to(args.device).eval().requires_grad_(False)
    if not all(0<k<len(model.model.layers) for k in args.layers): p.error('invalid residual depth')
    lens = build(model,enc,ids,args.layers,path,args.contexts)
    out = args.out or Path('runs')/time.strftime('%Y%m%d-%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    meta = dict(vars(args),source=str(path or 'local VJP'),words=words,ids=ids,
                torch=torch.__version__,transformers=transformers.__version__,
                revision=getattr(model.config,'_commit_hash',None))
    (out/'config.json').write_text(json.dumps(meta,default=str,indent=2))
    rows = []
    with torch.inference_mode(), (out/'trials.jsonl').open('w') as f:
        for i in range(0,len(words),2):
            for j,passage in enumerate(TEXTS[:args.texts]):
                for idx in ([i,i+1],[i+1,i]):
                    r = measure(model,tok,lens,[words[k] for k in idx],idx,ids,passage)
                    r['passage'] = j
                    print(json.dumps(r),file=f,flush=True)
                    rows.append(r)
                    print(len(rows),'/',args.pairs*args.texts*2,r['words'],flush=True)
    stats = summarize(rows)
    (out/'summary.json').write_text(json.dumps(stats,indent=2))
    report = ["Full-vocabulary boundary hits: "+str(hits(rows,ids,words)), 'Contrast | mean | positive pairs | descriptive pair bootstrap 95%']
    for k,v in stats.items():
        lo,hi = v['bootstrap95']
        report.append(f"{k:34} {v['mean']:+.5f}  {v['positive']}/{v['pairs']}  [{lo:+.5f}, {hi:+.5f}]")
    print(*report,sep='\n')
    (out/'report.txt').write_text('\n'.join(report)+'\n')
    print(out)
    if args.feedback:
        from feedback import probe, contrasts
        data = probe(model,tok,lens,args.feedback_layer,words,TEXTS[:args.texts])
        (out/'feedback.json').write_text(json.dumps(data,indent=2))
        summary = summarize(contrasts(data))
        (out/'feedback_summary.json').write_text(json.dumps(summary,indent=2))
        print('True labels minus shuffled labels:',summary)

if __name__=='__main__': main()
