"""Two-moons illustration: our open-loop tableau sampler (N=4) vs Euler, on a flow model and a diffusion model.
Both models are wrapped as a VE denoiser D(u; sigma); the sampler and its training are identical for both."""
import math, os, json, sys, time, torch, torch.nn as nn, numpy as np
from sklearn.datasets import make_moons
torch.manual_seed(0); np.random.seed(0)
dev=os.environ.get('DEV','cpu'); A0=80.0; SMIN=0.002; N=4
DS=os.environ['DS']   # dataset: moons | eight_gaussians | checkerboard | two_spirals
def data(n, seed=None):
    rng=np.random if seed is None else np.random.RandomState(seed)   # seed=None -> global numpy RNG, as make_moons(random_state=None)
    if DS=='moons':
        x,_=make_moons(n,noise=0.06,random_state=seed); x=(x-np.array([0.5,0.25]))/np.array([0.87,0.5])
    elif DS=='eight_gaussians':   # 8 Gaussians on a circle of radius 2, std 0.1
        k=rng.randint(0,8,n); th=2*np.pi*k/8; x=2.0*np.stack([np.cos(th),np.sin(th)],1)+0.1*rng.randn(n,2)
    elif DS=='checkerboard':      # FFJORD checkerboard (4x4 alternating unit squares), scaled from [-4,4]^2 to [-2,2]^2
        x1=rng.rand(n)*4-2; x2_=rng.rand(n)-rng.randint(0,2,n)*2; x2=x2_+(np.floor(x1)%2); x=np.stack([x1,x2],1)
    elif DS=='two_spirals':       # FFJORD 2spirals, scaled by 0.65 to fit the plotting window
        m=n//2; t=np.sqrt(rng.rand(m))*540*(2*np.pi)/360
        d1=np.stack([-np.cos(t)*t+rng.rand(m)*0.5, np.sin(t)*t+rng.rand(m)*0.5],1)
        x=np.concatenate([d1,-d1])/3+rng.randn(2*m,2)*0.1; x=0.65*x[rng.permutation(2*m)]
    return torch.tensor(x,dtype=torch.float32)
class MLP(nn.Module):
    def __init__(s,h=256,L=3):   # L hidden layers; default = the original 256x3 net
        super().__init__(); s._build(h,L)
        s.register_buffer('fr',torch.exp(torch.linspace(0,math.log(1000),16)))
    def _build(s,h,L):
        ls=[nn.Linear(2+32,h),nn.SiLU()]
        for _ in range(L-1): ls+=[nn.Linear(h,h),nn.SiLU()]
        s.f=nn.Sequential(*ls,nn.Linear(h,2))
    def load_state_dict(s,sd,*a,**k):   # rebuild to the checkpoint's width/depth (train_base.py nets are 512x4); conditioning unchanged
        ws=[v for n,v in sd.items() if n.startswith('f.') and n.endswith('.weight')]; s._build(ws[0].shape[0],len(ws)-1)
        return super().load_state_dict(sd,*a,**k)
    def forward(s,x,c):
        e=c[:,None]*s.fr[None]; return s.f(torch.cat([x,torch.sin(e),torch.cos(e)],1))
def train_flow(it=6000):
    m=MLP(); o=torch.optim.Adam(m.parameters(),1e-3); sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,it)
    for i in range(it):
        x1=data(1024); x0=torch.randn_like(x1); t=torch.rand(1024)
        xt=(1-t[:,None])*x0+t[:,None]*x1; l=((m(xt,t)-(x1-x0))**2).mean()
        o.zero_grad(); l.backward(); o.step(); sch.step()
    return m
def train_diff(it=6000, sd=1.0):
    m=MLP(); o=torch.optim.Adam(m.parameters(),1e-3); sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,it)
    for i in range(it):
        x=data(1024); s=torch.exp(torch.randn(1024)*1.2-1.2)[:,None]; u=x+s*torch.randn_like(x)
        cs=sd**2/(s**2+sd**2); co=s*sd/(s**2+sd**2).sqrt(); ci=1/(s**2+sd**2).sqrt()
        D=cs*u+co*m(ci*u,(s.log()/4)[:,0]); w=(s**2+sd**2)/(s*sd)**2
        l=(w*(D-x)**2).mean(); o.zero_grad(); l.backward(); o.step(); sch.step()
    return m
def den_flow(m):
    def D(u,s):  # VE coords u = x_t/t, sigma=(1-t)/t
        s=torch.as_tensor(s,dtype=torch.float32,device=u.device); t=1/(1+s); xt=t*u; return xt+(1-t)*m(xt,t.expand(u.shape[0]))
    return D
def den_diff(m,sd=1.0):
    def D(u,s):
        s=torch.as_tensor(s,dtype=torch.float32,device=u.device); cs=sd**2/(s**2+sd**2); co=s*sd/(s**2+sd**2).sqrt(); ci=1/(s**2+sd**2).sqrt()
        return cs*u+co*m(ci*u,(s.log()/4).expand(u.shape[0]))
    return D
def sc(s):   # MPS bug: a cpu 0-d tensor that is a view (grid[k], k>0) is read at offset 0 in ops with mps tensors -> pass a python float
    return float(s) if torch.is_tensor(s) and s.device.type=='cpu' and not s.requires_grad else s
def rho_grid(n,rho=7.0,smax=A0,smin=SMIN):
    i=torch.arange(n+1)/n; return (smax**(1/rho)+i*(smin**(1/rho)-smax**(1/rho)))**rho
def euler(D,z,grid,keep=False):  # Euler on the VE probability-flow ODE (= DDIM)
    u=grid[0]*z; tr=[u]
    for k in range(len(grid)-1):
        d=D(u,grid[k]); u=d+(grid[k+1]/grid[k])*(u-d); tr.append(u)
    return (u,tr) if keep else u
def heun(D,z,grid):
    u=grid[0]*z
    for k in range(len(grid)-1):
        s,s2=float(grid[k]),float(grid[k+1]); d1=(u-D(u,s))/s; u2=u+(s2-s)*d1   # floats: MPS misreads offset cpu 0-d views
        d2=(u2-D(u2,s2))/s2 if s2>0 else d1; u=u+(s2-s)*0.5*(d1+d2)
    return u
class Tableau(nn.Module):
    """u_k = a_k z + sum_{j<k} B_kj F_j, F_j = D(u_j; a_j); rows sum to 1 - a_k/a_0; a_0 fixed, a_1..a_N free (free endpoint)."""
    def __init__(s,grid):
        super().__init__(); a=grid[:N+1].clone(); a[N]=grid[N]
        s.w=nn.Parameter(torch.log(torch.expm1(torch.log(a[:-1]/a[1:]))))   # log-decrements, softplus
        B=torch.zeros(N,N); prev=torch.zeros(N)   # DDIM init on the same grid
        for k in range(N):
            r=a[k+1]/a[k]; cur=prev*r; cur[k]+=1-r; B[k]=cur; prev=cur
        s.B=nn.Parameter(B)
    def a(s):
        return A0*torch.exp(-torch.cumsum(nn.functional.softplus(s.w),0))
    def forward(s,D,z,keep=False):
        a=s.a(); al=torch.cat([torch.tensor([A0],device=a.device),a]); Fs=[]; u=A0*z; tr=[u]
        for k in range(N):
            Fs.append(D(u,al[k]))
            row=s.B[k,:k+1].clone(); row[k]=(1-al[k+1]/A0)-row[:k].sum()   # sub-diagonal fixed by the row sum
            u=al[k+1]*z+sum(row[j]*Fs[j] for j in range(k+1)); tr.append(u)
        return (u,tr,al) if keep else u
def mmd(x,y,bw=(0.05,0.1,0.2,0.5,1.0)):
    xy=torch.cat([x,y]); d=torch.cdist(xy,xy)**2; K=sum(torch.exp(-d/(2*b*b)) for b in bw)
    n=len(x); return K[:n,:n].mean()+K[n:,n:].mean()-2*K[:n,n:].mean()
def fit(D,zpool,refpool,cost,it=1500,bs=None,lr=0.02):
    bs=int(os.environ.get('BS','512')) if bs is None else bs
    bw=tuple(float(v) for v in os.environ.get('MMD_BW','0.05,0.1,0.2,0.5,1.0').split(','))
    if os.environ.get('MMD_MED'):   # single/multi-scale bandwidths as multiples of the teacher pool's median pairwise distance
        sub=refpool[torch.randperm(len(refpool),generator=torch.Generator().manual_seed(9))[:2000]]; dd=torch.cdist(sub,sub)
        med=float(dd[torch.triu(torch.ones_like(dd),1)>0].median()); bw=tuple(med*float(k) for k in os.environ['MMD_MED'].split(','))
    T=Tableau(rho_grid(N)).to(dev); o=torch.optim.Adam(T.parameters(),lr); g=torch.Generator().manual_seed(int(os.environ.get('FIT_SEED','1')))
    for i in range(it):
        idx=torch.randint(len(zpool),(bs,),generator=g).to(dev); y=T(D,zpool[idx])
        if cost=='num': l=((y-refpool[idx])**2).sum(1).mean()
        else: l=mmd(y,refpool[torch.randint(len(refpool),(bs,),generator=g).to(dev)],bw)
        o.zero_grad(); l.backward(); o.step()
    return T
if __name__=='__main__':
    out={}; t0=time.time()
    import os
    if os.path.exists(f"{DS}/nets.pt"):
        sd=torch.load(f"{DS}/nets.pt"); mf,md=MLP(),MLP(); mf.load_state_dict(sd['flow']); md.load_state_dict(sd['diffusion']); mf.to(dev); md.to(dev)
    else:
        mf,md=train_flow(),train_diff(); torch.save({'flow':mf.state_dict(),'diffusion':md.state_dict()},f"{DS}/nets.pt")
    LR=float(os.environ.get('LR','0.02')); IT=int(os.environ.get('IT','1500')); ONLY=os.environ.get('ONLY')
    models={'flow':den_flow(mf),'diffusion':den_diff(md)}
    if ONLY: models={ONLY:models[ONLY]}
    print('trained',round(time.time()-t0),'s',flush=True)
    for name,D in models.items():
        for p in [] : pass
        zpool=torch.randn(20000,2,generator=torch.Generator().manual_seed(2)).to(dev); zte=torch.randn(5000,2,generator=torch.Generator().manual_seed(3)).to(dev)
        with torch.no_grad(): ref=heun(D,zpool,rho_grid(128)); refte=heun(D,zte,rho_grid(128))
        true=data(5000,seed=7).to(dev)
        res={}
        with torch.no_grad():
            for nm,g in [('euler4',rho_grid(4)),('euler100',rho_grid(100))]:
                y=euler(D,zte,g); res[nm]=dict(mmd_data=float(mmd(y,true)),mse_ref=float(((y-refte)**2).sum(1).mean()))
            res['heun128_ref']=dict(mmd_data=float(mmd(refte,true)),mse_ref=0.0)
        Ts={}
        for cost in os.environ.get('COSTS','num,dist').split(','):
            T=fit(D,zpool,ref,cost,it=IT,lr=LR); Ts[cost]=T
            with torch.no_grad(): y=T(D,zte)
            res['ours4_'+cost]=dict(mmd_data=float(mmd(y,true)),mse_ref=float(((y-refte)**2).sum(1).mean()),a=[round(float(v),4) for v in T.a()])
        out[name]=res; torch.save({c:{k:v.cpu() for k,v in T.state_dict().items()} for c,T in Ts.items()},f'{DS}/ctl_{name}_lr{LR}_it{IT}.pt')
        print(name,json.dumps(res),flush=True)
    json.dump(out,open(f"{DS}/results_{ONLY or 'all'}_lr{LR}_it{IT}.json",'w'),indent=1); print('total',round(time.time()-t0),'s')
