"""Diagnosis of our sampler: grid over MMD bandwidth/batch/IT (+ paired-MSE control), val W2 selection, final eval via eval10k.
Usage: diag.py prep | cfg MODEL CFGNAME | final   (DS env; PYTHONPATH has POT)"""
import os, sys, json, time, itertools, torch, numpy as np
torch.set_num_threads(1)
import core
from core import *
import eval10k
DIR=f'{DS}/diag'; os.makedirs(DIR+'/out',exist_ok=True)
POOL=int(os.environ.get('POOL','20000')); NVAL=int(os.environ.get('NVAL','10000')); NOISE_VAL=701; DATA_VAL=801
BWS={'cur':dict(MMD_BW='0.05,0.1,0.2,0.5,1.0'),'small':dict(MMD_BW='0.01,0.02,0.05,0.1,0.2'),
     **{f'm{k}':dict(MMD_MED=str(k)) for k in (0.1,0.25,0.5,1)}}
ROWS={'diffusion':['euler100','ours','euler4','dpmpp','ipndm','gits','ld3','amed','gs','gas'],'flow':['euler100','ours','euler4','dpmpp','ipndm','dss','bezier']}
def grid():
    g={f'bw{b}_bs{bs}_it{it}':dict(cost='dist',BS=str(bs),IT=it,**BWS[b]) for b in BWS for bs in (512,2048) for it in (1500,5000)}
    g['num_cur']=dict(cost='num',BS='512',IT=1500); return g
def models():
    sd=torch.load(f'{DS}/nets.pt'); mf,md=MLP(),MLP(); mf.load_state_dict(sd['flow']); md.load_state_dict(sd['diffusion'])
    for m in (mf,md): m.requires_grad_(False)
    return {'flow':den_flow(mf),'diffusion':den_diff(md)}
def pools(name,D):
    p=f'{DIR}/ref_{name}.pt'
    if os.path.exists(p): return torch.load(p)
    zp=torch.randn(20000,2,generator=torch.Generator().manual_seed(2))[:POOL]
    with torch.no_grad(): r=heun(D,zp,rho_grid(128))
    torch.save((zp,r),p+'.tmp'); os.replace(p+'.tmp',p); return zp,r
def sample(T,D,seed,n):
    with torch.no_grad(): return T(D,torch.randn(n,2,generator=torch.Generator().manual_seed(seed))).cpu()
def build(name,D,cfg):
    zp,r=pools(name,D)
    for k in ('MMD_BW','MMD_MED'): os.environ.pop(k,None)
    for k in ('MMD_BW','MMD_MED','BS'):
        if k in cfg: os.environ[k]=cfg[k]
    return fit(D,zp,r,cfg['cost'],it=cfg['IT'],lr=0.02)
if __name__=='__main__':
    mode=sys.argv[1]; Ds=models()
    if mode=='prep':
        for n,D in Ds.items(): pools(n,D)
    elif mode=='cfg':
        name,cn=sys.argv[2],sys.argv[3]; cfg=grid()[cn]; D=Ds[name]; t0=time.time(); T=build(name,D,cfg)
        torch.save(T.state_dict(),f'{DIR}/{name}_{cn}.pt'); y=sample(T,D,NOISE_VAL,NVAL)
        v=eval10k.w2(y.numpy(),eval10k.data(DS,NVAL,DATA_VAL)); json.dump(dict(model=name,cfg=cn,val_w2=v,a=[float(x) for x in T.a()],sec=round(time.time()-t0)),open(f'{DIR}/val_{name}_{cn}.json','w'))
        print(name,cn,v,flush=True)
    else:
        from multiprocessing import get_context
        res={}; tasks=[]; sel={}
        for name,D in Ds.items():
            vals={c:json.load(open(f'{DIR}/val_{name}_{c}.json'))['val_w2'] for c in grid() if os.path.exists(f'{DIR}/val_{name}_{c}.json')}
            res[name]=dict(val_w2=vals); best=min((c for c in vals if c!='num_cur'),key=vals.get); sel[name]=best
            for tag,cn in (('diag_best',best),('diag_num','num_cur')):
                T=Tableau(rho_grid(N)); T.load_state_dict(torch.load(f'{DIR}/{name}_{cn}.pt'))
                ye={s:sample(T,D,s,10000) for s in eval10k.NS}; torch.save({'yeval':ye},f'{DS}/out/{name}_{tag}.pt')
                tasks+=[(DS,f'{name}_{tag}','data',i) for i in range(5)]
            res[name]['chosen']=best
        for t in tasks:
            if os.path.exists(eval10k.key(t)): os.remove(eval10k.key(t))
        todo=list(tasks)
        with get_context('spawn').Pool(min(20,len(todo) or 1),maxtasksperchild=1) as p: p.map(eval10k.solve,todo)
        W=json.load(open(f'{DS}/w2_results.json')); get=lambda t: json.load(open(eval10k.key(t)))['w2']
        ms=lambda v: (float(np.mean(v)),float(np.std(v,ddof=1)))
        L=[f'# {DS}: W2 to data (n=10k, mean +- std over 5 eval sets)','','| model | method | W2 |','|---|---|---|']
        miss=[f'{n}:{c}' for n in Ds for c in grid() if c not in res[n]['val_w2']]; L[1:1]=['',f"Finished grid cells: {sum(len(res[n]['val_w2']) for n in Ds)}/{len(grid())*len(Ds)}; unfinished (timed out, excluded from selection): {', '.join(miss) or 'none'}"]
        L.append(f"| - | floor | {W['floor']['mean']:.4f} +- {W['floor']['std']:.4f} |")
        for name in Ds:
            for lab,m in [('euler100','euler100'),('ours (current)','ours')]+[(x,x) for x in (['gs','gas'] if name=='diffusion' else ['dss'])]:
                d=W[name][m]['w2_data']; L.append(f"| {name} | {lab} | {d['mean']:.4f} +- {d['std']:.4f} |")
            for tag,lab in (('diag_best',f"ours diag best ({res[name]['chosen']})"),('diag_num','ours paired-MSE num (current settings)')):
                v=[get((DS,f'{name}_{tag}','data',i)) for i in range(5)]; m,s=ms(v); res[name][tag]=dict(mean=m,std=s,vals=v); L.append(f"| {name} | {lab} | {m:.4f} +- {s:.4f} |")
        L+=['','## Per-eval-set W2 to data (eval sets i=0..4: noise 101-105 vs data 201-205; paired across rows)','','| model | method | set0 | set1 | set2 | set3 | set4 |','|---|---|---|---|---|---|---|']
        for name in Ds:
            res[name]['per_set']={}
            for m in ROWS[name]:
                v=W[name][m]['w2_data']['vals']; res[name]['per_set'][m]=v; L.append(f"| {name} | {m} | "+' | '.join(f'{x:.5f}' for x in v)+' |')
            for tag in ('diag_best','diag_num'):
                v=res[name][tag]['vals']; res[name]['per_set'][tag]=v; L.append(f"| {name} | {tag} | "+' | '.join(f'{x:.5f}' for x in v)+' |')
        res['floor_per_set']=W['floor']['vals']; L.append('| - | floor (true vs true) | '+' | '.join(f'{x:.5f}' for x in W['floor']['vals'])+' |')
        L+=['','## Validation W2 (noise 701 vs data 801, n=10k), every grid cell','','| cfg | '+' | '.join(Ds)+' |','|---|'+'---|'*len(Ds)]
        for c in grid(): L.append(f'| {c} | '+' | '.join(f"{res[n]['val_w2'].get(c,float('nan')):.4f}" for n in Ds)+' |')
        json.dump(res,open(f'{DIR}/diag_results.json','w'),indent=1); open(f'{DIR}/diag_table.md','w').write('\n'.join(L)+'\n'); print('\n'.join(L))
