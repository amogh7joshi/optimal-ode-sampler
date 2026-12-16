"""Search for references to the six sigN_epi_* controls: names, sha256, run ids, numeric values. Read-only."""
import os,re,json,hashlib,sys
R='/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/'
S=R+'results/experiments/final_ours/edm2/sigmaN/'
tags=['a0p002','a0p005','a0p01','a0p02','a0p06','a0p1']
names=['sigN_epi_'+t for t in tags]
hashes={}
for t in tags:
    b=open(S+f'controls/sigN_epi_{t}.json','rb').read(); hashes[t]=hashlib.sha256(b).hexdigest()
res=[json.loads(l) for l in open(S+'results.jsonl') if l.strip()]
nums={}
for r in res:
    if '_epi_' in r['method']:
        t=r['method'].split('_epi_')[1].replace('_val10k','')
        nums[t]=[repr(r['fid']),repr(r['fd_dinov2'])]
heldout=json.load(open(S+'heldout/endpoints_ref.json'))
for t in tags:
    nums[t].append(repr(heldout['sigN_epi_'+t]['heldout_J_fp64mmd']))
pats={'name':re.compile(r'sigN_epi(?!i)'),'ours_name':re.compile(r'ours_sigN_epi(?!i)')}
# jobids of epi val10k
jobs=open(S+'jobs.txt').read()
roots=['results','docs','data','consolidated','analysis','analytic','page','scripts','src']
skipdirs={'__pycache__','.git','feats'}
exts=('.json','.jsonl','.csv','.md','.txt','.html','.py','.log','.sbatch','.tex','.yaml','.yml','.out','.err','.lock')
hits={}
def add(f,k,line): hits.setdefault(f,{}).setdefault(k,[]).append(line)
for root in roots:
    for dp,dn,fn in os.walk(R+root):
        dn[:]=[d for d in dn if d not in skipdirs]
        for f in fn:
            p=os.path.join(dp,f)
            if p.startswith(S) : continue
            if not f.endswith(exts): continue
            try:
                if os.path.getsize(p)>200e6: continue
                t=open(p,errors='replace').read()
            except Exception: continue
            rel=p[len(R):]
            if pats['name'].search(t): add(rel,'name','')
            for tg,h in hashes.items():
                if h[:12] in t: add(rel,'sha',tg)
            for tg,vs in nums.items():
                for v in vs:
                    k=v[:9]
                    if len(k)>=8 and k in t: add(rel,'num',tg+':'+k)
for f,d in sorted(hits.items()): print(f,{k:(sorted(set(v))[:8]) for k,v in d.items()})
