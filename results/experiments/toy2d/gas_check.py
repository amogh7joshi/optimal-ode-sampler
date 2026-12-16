"""Does GAS's adversarial term matter? Replicates base.py gs/gas training and logs grad norms of MSE vs 0.1*adv wrt (w,W)."""
import sys, torch, torch.nn as nn, torch.nn.functional as Fn
sys.argv=[sys.argv[0],'diffusion','euler4']
exec(open('base.py').read().split("# ---------- methods ----------")[0])
w=nn.Parameter(init_logits(rho_grid(4)).to(dev)); W=nn.Parameter(torch.tensor([AB[min(k,3)]+[0.]*(3-min(k,3)) for k in range(4)],device=dev))
def s_gs(z):
    g=logsig_grid(w); u=g[0]*z; hist=[]
    for k in range(4):
        hist.insert(0,fve(u,g[k])); u=u+(g[k+1]-g[k])*sum(W[k,j]*hist[j] for j in range(k+1))
    return u
with torch.no_grad(): tref=teacher_ve(zpool)
disc=nn.Sequential(nn.Linear(2,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,1)).to(dev); od=torch.optim.Adam(disc.parameters(),1e-3); o=torch.optim.Adam([w,W],0.01); gen=torch.Generator().manual_seed(1)
for i in range(1500):
    idx=torch.randint(len(zpool),(BS,),generator=gen).to(dev); y=s_gs(zpool[idx]); mse=((y-tref[idx])**2).sum(1).mean()
    ld=Fn.softplus(-disc(tref[idx])).mean()+Fn.softplus(disc(y.detach())).mean(); od.zero_grad(); ld.backward(); od.step()
    adv=0.1*Fn.softplus(-disc(y)).mean()
    if i in (0,10,100,500,1000,1499):
        gm=torch.autograd.grad(mse,[w,W],retain_graph=True); ga=torch.autograd.grad(adv,[w,W],retain_graph=True)
        n=lambda g: float(torch.sqrt(sum((x**2).sum() for x in g)))
        print(i,'mse',float(mse),'adv',float(adv),'|g_mse|',n(gm),'|g_adv|',n(ga),'ratio',n(ga)/n(gm),flush=True)
    o.zero_grad(); (mse+adv).backward(); o.step()
