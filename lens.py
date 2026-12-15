"""Weighted offset lens, h_l = input to decoder block l, h_L before final norm."""
import torch
from torch.nn.functional import normalize

CAL = [
    "After lunch the students walked down the corridor to discuss their notes. ",
    "Please check that all the figures in the table agree with the original record. ",
    "The manager returned in the afternoon and asked for a short account of events. ",
    "An old photograph showed the building as it looked several decades earlier. ",
]

def capture(model, ids, layers, grad=False):
    states = {}
    def hook(k):
        def save(mod, inputs, out):
            h = out[0] if isinstance(out,tuple) else out
            if grad and k == min(layers):
                h.requires_grad_(True)
            states[k] = h
        return save
    handles = [model.model.layers[k-1].register_forward_hook(hook(k)) for k in layers]
    try:
        last = model.model(input_ids=ids,use_cache=False).last_hidden_state
    finally:
        for h in handles:
            h.remove()
    return last, states

def directions(now,later):
    unit = normalize(now)
    perp = later - (later*unit).sum(-1,keepdim=True)*unit
    return dict(now=unit,later=normalize(later),perp=normalize(perp),full=normalize(now+later))

def build(model, enc, ids, layers, path=None, contexts=4):
    device = model.device
    U = model.lm_head.weight[ids].float()*model.model.norm.weight.float()
    if path:
        sl = torch.load(path,map_location='cpu',weights_only=True)
        a,b = float(sl['nA']),float(sl['nB'])
        out = {}
        for k in layers:
            idx = list(map(int,sl['layers'])).index(k)
            J = (a*sl['JwA'][idx].float()+b*sl['JwB'][idx].float())/(a+b)
            out[k] = directions(U@J[0].to(device),U@J[1:].sum(0).to(device))
        return out
    # Vector-Jacobian products for the selected rows only. One source window per passage.
    L = len(model.model.layers)
    acc = {k:torch.zeros(2,*U.shape,device=device) for k in layers}
    weights = (1-torch.arange(1,96,device=device)/128)[:,None]
    for j in range(contexts):
        seq = enc(CAL[j]*32)[:144]
        t = 111 if j%2==0 else 143
        _,h = capture(model,torch.tensor([seq],device=device),sorted(set(layers+[L])),True)
        y = U@h[L][0,t].float()
        for i in range(len(ids)):
            grads = torch.autograd.grad(y[i],[h[k] for k in layers],retain_graph=i+1<len(ids))
            for k,g in zip(layers,grads):
                acc[k][0,i] += g[0,t].float()
                acc[k][1,i] += (g[0,t-95:t].flip(0).float()*weights).sum(0)
        del h,y,_
        print('Local lens calibration',j+1,'/',contexts,flush=True)
    return {k:directions(*a) for k,a in acc.items()}
