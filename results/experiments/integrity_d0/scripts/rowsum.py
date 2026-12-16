"""Row-sum consistency audit: condition sum_j B[k,j] = 1 - a_k/a_0 (src/tableau.py). Prints max |violation| per control + last-row violation, sha256."""
import json,sys,hashlib,glob
D='/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/final_ours/edm2/'
def chk(p):
    c=json.load(open(p)); a=c['a']; B=c['B']
    v=[sum(B[k])-(1-a[k]/a[0]) for k in range(len(B))]
    return c,v
pats=sys.argv[1:] or [D+'controls/finB_N4_s125*.json',D+'sigmaN/controls/*.json']
for pat in pats:
  for p in sorted(glob.glob(pat)):
    c,v=chk(p); h=hashlib.sha256(open(p,'rb').read()).hexdigest()[:12]
    print(p.split('edm2/')[1],'n=%d'%c.get('n',-1),'seed',c.get('seed'),'ev',c.get('endpoint_variant'),'aNfix',c.get('a_n_fixed'),'a_N=%.6g'%c['a'][-1],'sumB_N=%.6f'%sum(c['B'][-1]),'viol_last=%+.3e'%v[-1],'max|viol_rows<N|=%.1e'%max(abs(x) for x in v[:-1]),h)
