"""Two-moons re-implementations of the comparison samplers, all at 4 NFE (simplified 2D versions; illustration only).
Training-free on both models; learned baselines only on their own model class (diffusion: GITS, LD3, AMED, GS, GAS; flow: DSS, BezierFlow)."""
import sys, json, torch, torch.nn as nn, torch.nn.functional as Fn, numpy as np
from core import *
model, meth = sys.argv[1], sys.argv[2]
torch.manual_seed(0)
sd=torch.load(f"{DS}/nets.pt"); net=MLP(); net.load_state_dict(sd[model]); net.to(dev); net.requires_grad_(False)
D = den_flow(net) if model=='flow' else den_diff(net)
zpool=torch.randn(20000,2,generator=torch.Generator().manual_seed(2)).to(dev)
zte=torch.randn(2000,2,generator=torch.Generator().manual_seed(5)).to(dev)
true=data(2000,seed=11).to(dev); SMAX,SMIN=80.,0.002; IT=1500; BS=512
def fve(u,s): s=sc(s); return (u-D(u,s))/s
VE=lambda u,s: u/(1+float(s))          # plotting normalisation used for every VE state
AB=[[1.],[1.5,-.5],[23/12,-16/12,5/12],[55/24,-59/24,37/24,-9/24]]
# ---------- samplers (return final x, list of plotted states) ----------
def s_euler(z,g):
    u=g[0]*z; tr=[VE(u,g[0])]
    for k in range(len(g)-1): d=D(u,g[k]); u=d+(g[k+1]/g[k])*(u-d); tr.append(VE(u,g[k+1]))
    return u,tr
def s_dpmpp(z,g):
    u=g[0]*z; tr=[VE(u,g[0])]; Dp=None; hp=None; n=len(g)-1
    for k in range(n):
        d=D(u,g[k]); h=torch.log(g[k]/g[k+1])
        if Dp is None or k==n-1: Du=d                       # first step and lower_order_final
        else: r=hp/h; Du=(1+1/(2*r))*d-(1/(2*r))*Dp
        u=(g[k+1]/g[k])*u+(1-g[k+1]/g[k])*Du; Dp,hp=d,h; tr.append(VE(u,g[k+1]))
    return u,tr
def s_ipndm(z,g,ge=None):
    ge=g if ge is None else ge; u=g[0]*z; tr=[VE(u,g[0])]; hist=[]
    for k in range(len(g)-1):
        hist.insert(0,(u-D(u,ge[k]))/sc(g[k])); c=AB[min(k,3)]
        u=u+(g[k+1]-g[k])*sum(ci*hi for ci,hi in zip(c,hist)); tr.append(VE(u,g[k+1]))
    return u,tr
def teacher_ve(z): return heun(D,z,rho_grid(128))
def teacher_flow(z,n=100,keep=False):
    x=z; xs=[x]
    for i in range(n): x=x+net(x,torch.full((len(x),),i/n,device=x.device))/n; xs.append(x)
    return (x,torch.stack(xs)) if keep else x
def logsig_grid(w,lo=SMIN,hi=SMAX):                        # softmax increments in log sigma, ends fixed
    c=torch.cat([torch.zeros(1,device=w.device),torch.cumsum(torch.softmax(w,0),0)])
    return torch.exp(np.log(hi)+c*(np.log(lo)-np.log(hi)))
def init_logits(g): inc=torch.log(g[:-1]/g[1:]); return torch.log(inc/inc.sum())
def train(params,lossf,lr=float(__import__("os").environ.get("LR","0.01")),it=IT):
    o=torch.optim.Adam(params,lr); gen=torch.Generator().manual_seed(1)
    for i in range(it):
        l=lossf(gen); o.zero_grad(); l.backward(); o.step()
# ---------- methods ----------
info={}
if meth=='euler4': run=lambda z: s_euler(z,rho_grid(4))
elif meth=='euler100': run=lambda z: s_euler(z,rho_grid(100))
elif meth=='dpmpp': run=lambda z: s_dpmpp(z,rho_grid(4))
elif meth=='ipndm': run=lambda z: s_ipndm(z,rho_grid(4))
elif meth=='ours':
    T=Tableau(rho_grid(N)).to(dev); T.load_state_dict(torch.load(f'{DS}/ctl_{model}_lr0.02_it1500.pt')['dist'])
    def run(z):
        y,tr,al=T(D,z,keep=True); return y,[VE(t,s) for t,s in zip(tr,al)]
    info['sigma']=[round(float(v),4) for v in T(D,zte[:2],keep=True)[2]]
elif meth=='gits':                                         # DP over a 100-step fine grid, local DDIM error, then iPNDM
    G=rho_grid(100); zc=torch.randn(256,2,generator=torch.Generator().manual_seed(4)).to(dev)
    with torch.no_grad():
        Ts=[G[0]*zc]
        for i in range(100): Ts.append(heun(D,Ts[-1]/G[i],G[i:i+2]) if False else None) if False else None
        u=G[0]*zc; Ts=[u]
        for i in range(100):
            s,s2=G[i],G[i+1]; d1=fve(u,s); u2=u+(s2-s)*d1; d2=fve(u2,s2); u=u+(s2-s)*0.5*(d1+d2); Ts.append(u)
        C=torch.full((101,101),float('inf'))
        for i in range(100):
            d=D(Ts[i],G[i])
            for j in range(i+1,101): C[i,j]=float((((d+(G[j]/G[i])*(Ts[i]-d))-Ts[j])**2).sum(1).mean())
        V=torch.full((5,101),float('inf')); P=torch.zeros((5,101),dtype=torch.long); V[0,0]=0
        for k in range(1,5):
            for j in range(101):
                c=V[k-1]+C[:,j]; P[k,j]=int(torch.argmin(c)); V[k,j]=c[P[k,j]]
        idx=[100]
        for k in range(4,0,-1): idx.insert(0,int(P[k,idx[0]]))
    g=G[idx]; info['sigma']=[round(float(v),4) for v in g]; run=lambda z: s_ipndm(z,g)
elif meth=='ld3':                                          # decoupled learned times, iPNDM base, 100 training samples
    w=nn.Parameter(init_logits(rho_grid(4)).to(dev)); we=nn.Parameter(init_logits(rho_grid(4)).to(dev))
    z100=zpool[:100]
    with torch.no_grad(): t100=teacher_ve(z100)
    train([w,we],lambda gen: ((s_ipndm(z100,logsig_grid(w),logsig_grid(we))[0]-t100)**2).sum(1).mean())
    run=lambda z: s_ipndm(z,logsig_grid(w),logsig_grid(we)); info['sigma']=[round(float(v),4) for v in logsig_grid(w)]
elif meth=='amed':                                         # 2 steps x (intermediate + final) = 4 NFE; learned r_k, c_k
    g=rho_grid(2).to(dev); r=nn.Parameter(torch.zeros(2,device=dev)); c=nn.Parameter(torch.zeros(2,device=dev))
    def s_amed(z):
        u=g[0]*z; tr=[VE(u,g[0])]; outs=[]
        for k in range(2):
            rk=torch.sigmoid(r[k]); s=g[k]**(1-rk)*g[k+1]**rk
            us=u+(s-g[k])*fve(u,g[k]); tr.append(VE(us,s))
            u=u+(g[k+1]-g[k])*(1+c[k])*fve(us,s); tr.append(VE(u,g[k+1])); outs.append(u)
        return u,tr,outs
    with torch.no_grad():
        u=g[0]*zpool; tg=[]
        for k in range(2): u=heun(D,u/g[k],rho_grid(64,smax=float(g[k]),smin=float(g[k+1]))); tg.append(u)
    def L(gen):
        idx=torch.randint(len(zpool),(BS,),generator=gen).to(dev); outs=s_amed(zpool[idx])[2]
        return sum(((o-t[idx])**2).sum(1).mean()/float(g[k+1]+1)**2 for k,(o,t) in enumerate(zip(outs,tg)))
    train([r,c],L); run=lambda z: s_amed(z)[:2]
elif meth in ('gs','gas'):                                 # learned times + multistep coefficients (init iPNDM); GAS adds adversarial loss
    w=nn.Parameter(init_logits(rho_grid(4)).to(dev)); W=nn.Parameter(torch.tensor([AB[min(k,3)]+[0.]*(3-min(k,3)) for k in range(4)],device=dev))
    def s_gs(z):
        g=logsig_grid(w); u=g[0]*z; tr=[VE(u,g[0])]; hist=[]
        for k in range(4):
            hist.insert(0,fve(u,g[k])); u=u+(g[k+1]-g[k])*sum(W[k,j]*hist[j] for j in range(k+1)); tr.append(VE(u,g[k+1]))
        return u,tr
    with torch.no_grad(): tref=teacher_ve(zpool)
    if meth=='gas':
        disc=nn.Sequential(nn.Linear(2,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,1)).to(dev); od=torch.optim.Adam(disc.parameters(),1e-3)
    def L(gen):
        idx=torch.randint(len(zpool),(BS,),generator=gen).to(dev); y=s_gs(zpool[idx])[0]; l=((y-tref[idx])**2).sum(1).mean()
        if meth=='gas':
            ld=Fn.softplus(-disc(tref[idx])).mean()+Fn.softplus(disc(y.detach())).mean(); od.zero_grad(); ld.backward(); od.step()
            l=l+0.1*Fn.softplus(-disc(y)).mean()
        return l
    train([w,W],L); run=s_gs; info['sigma']=[round(float(v),4) for v in logsig_grid(w)]
elif meth=='dss':                                          # flow coords: softmax dt + velocity multistep coefficients (init Euler); per-step MSE + final Huber
    w=nn.Parameter(torch.zeros(4,device=dev)); W=nn.Parameter(torch.eye(4,device=dev)[:, :].clone())
    with torch.no_grad(): tf,tall=teacher_flow(zpool,keep=True)
    def s_dss(z):
        t=torch.cat([torch.zeros(1,device=dev),torch.cumsum(torch.softmax(w,0),0)]); x=z; tr=[x]; vs=[]
        for k in range(4):
            vs.insert(0,net(x,t[k].expand(len(x)))); x=x+(t[k+1]-t[k])*sum(W[k,j]*vs[j] for j in range(k+1)); tr.append(x)
        return x,tr,t
    def L(gen):
        idx=torch.randint(len(zpool),(BS,),generator=gen).to(dev); y,tr,t=s_dss(zpool[idx])
        ks=[int(round(float(v)*100)) for v in t[1:]]
        l=sum(((tr[k+1]-tall[ks[k],idx])**2).sum(1).mean() for k in range(3))
        return l+1000*Fn.huber_loss(y,tf[idx],delta=0.001)
    train([w,W],L); run=lambda z: s_dss(z)[:2]; info['t']=[round(float(v),4) for v in s_dss(zte[:2])[2]]
elif meth=='bezier':                                       # flow coords: Euler on a learned cubic Bezier time reparameterisation
    p=nn.Parameter(torch.zeros(3,device=dev))
    def tgrid():
        q=torch.cumsum(Fn.softplus(p),0); q=q/q[-1]; P=torch.cat([torch.zeros(1,device=dev),q[:2],torch.ones(1,device=dev)])
        s=torch.linspace(0,1,5,device=dev); return (1-s)**3*P[0]+3*(1-s)**2*s*P[1]+3*(1-s)*s**2*P[2]+s**3*P[3]
    def s_bez(z):
        t=tgrid(); x=z; tr=[x]
        for k in range(4): x=x+(t[k+1]-t[k])*net(x,t[k].expand(len(x))); tr.append(x)
        return x,tr
    with torch.no_grad(): tf=teacher_flow(zpool)
    train([p],lambda gen:(lambda idx:((s_bez(zpool[idx])[0]-tf[idx])**2).sum(1).mean())(torch.randint(len(zpool),(BS,),generator=gen).to(dev)))
    run=s_bez; info['t']=[round(float(v),4) for v in tgrid()]
with torch.no_grad(): y,tr=run(zte)
info['mmd']=float(mmd(y,true))
EVAL_SEEDS=[101,102,103,104,105]                           # held-out noise sets for evaluate.py (never used in training)
NEVAL=int(__import__("os").environ.get("NEVAL","10000")); NSL=int(__import__("os").environ.get("NSL","100000"))
with torch.no_grad():
    yeval={s: run(torch.randn(NEVAL,2,generator=torch.Generator().manual_seed(s)).to(dev))[0].cpu() for s in EVAL_SEEDS}
    ysl=run(torch.randn(NSL,2,generator=torch.Generator().manual_seed(106)).to(dev))[0].cpu()   # sliced-W2 sample (noise seed 106)
torch.save({'y':y.cpu(),'tr':torch.stack([t[:14] for t in tr]).cpu(),'info':info,'yeval':yeval,'ysl':ysl},f'{DS}/out/{model}_{meth}.pt.tmp'); __import__('os').replace(f'{DS}/out/{model}_{meth}.pt.tmp',f'{DS}/out/{model}_{meth}.pt')
print(model,meth,json.dumps(info))
