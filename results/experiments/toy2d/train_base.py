"""Train the 2-D base models (flow + diffusion) for moons / eight_gaussians / checkerboard / two_spirals, then check
reference quality. Self-contained: torch + numpy + matplotlib, optional POT (`ot`) / scipy / torchdiffeq / sklearn.

Recipe (Lipman et al. 2024, "Flow Matching Guide and Code", examples/2d_flow_matching.ipynb): MLP 4 hidden layers x 512,
SiLU(=Swish), Adam lr 1e-3 constant, batch 4096, 20k iterations. Added: EMA of weights (decay 0.999, saved as the model;
EDM/EDM2 practice). Both model classes use the same net/optimiser; only the loss differs.

Conventions are IDENTICAL to core.py so the sampler code is unchanged:
  flow      : x_t=(1-t) x0 + t x1, x0~N(0,I), net(x_t, t) -> x1-x0, t~U[0,1]
  diffusion : EDM preconditioning, sigma_data=1, net(c_in u, log(sigma)/4), ln sigma ~ N(-1.2, 1.2^2), EDM loss weight
  net input : [x, sin(c*fr), cos(c*fr)], fr = exp(linspace(0, ln 1000, 16)); layers in nn.Sequential `f` (keys f.0, f.2, ...)
Output: OUT/{ds}/nets.pt = {'flow': state_dict, 'diffusion': state_dict, 'arch': {'h','L'}, 'raw': {...}, 'meta': {...}}
(core.py / base.py index only ['flow'] / ['diffusion']; core.MLP.load_state_dict rebuilds to the checkpoint's width/depth).

Reference check (after training, or --eval-only on an existing OUT/{ds}/nets.pt): from the SAME noise,
  euler100 : core.py Euler/DDIM on the VE PF-ODE, rho=7 grid, sigma 80 -> 0.002 (the current reference)
  rk4_K    : RK4 on du/dlog(sigma) = u - D(u; sigma), K uniform steps in log sigma, same endpoints (high accuracy;
             rk4_2K is also run and W2(rk4_K, rk4_2K) is printed as a convergence check)
  dopri5   : torchdiffeq dopri5 rtol=atol=1e-6 on the same ODE, if torchdiffeq is installed
  flow_native_rk4 : flow model only, RK4 on dx/dt = v(x,t), t: 0 -> 1, x(0)=z (native coordinates)
and reports exact W2 to fresh data vs the data-vs-data floor at the same n, sliced W2 at large n, checkerboard in-square
fraction, and writes OUT/{ds}/ref_check.json + ref_check.png.

Usage:  python train_base.py --out DIR [--datasets moons,eight_gaussians,checkerboard,two_spirals] [--iters 20000]
        python train_base.py --out DIR --eval-only          # check existing DIR/{ds}/nets.pt
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn

A0, SMIN = 80.0, 0.002

# ----------------------------------------------------------------------------- data (identical to core.data)
def make_moons_np(n, noise, rng):
    no = n // 2; ni = n - no
    X = np.vstack([np.append(np.cos(np.linspace(0, np.pi, no)), 1 - np.cos(np.linspace(0, np.pi, ni))),
                   np.append(np.sin(np.linspace(0, np.pi, no)), 1 - np.sin(np.linspace(0, np.pi, ni)) - .5)]).T
    X = X[rng.permutation(n)]; return X + rng.normal(scale=noise, size=X.shape)

def data(ds, n, seed=None):
    rng = np.random if seed is None else np.random.RandomState(seed)
    if ds == 'moons':
        try:
            from sklearn.datasets import make_moons; x, _ = make_moons(n, noise=0.06, random_state=seed)
        except ImportError:
            x = make_moons_np(n, 0.06, rng)
        x = (x - np.array([0.5, 0.25])) / np.array([0.87, 0.5])
    elif ds == 'eight_gaussians':
        k = rng.randint(0, 8, n); th = 2 * np.pi * k / 8; x = 2.0 * np.stack([np.cos(th), np.sin(th)], 1) + 0.1 * rng.randn(n, 2)
    elif ds == 'checkerboard':
        x1 = rng.rand(n) * 4 - 2; x2_ = rng.rand(n) - rng.randint(0, 2, n) * 2; x2 = x2_ + (np.floor(x1) % 2); x = np.stack([x1, x2], 1)
    elif ds == 'two_spirals':
        m = n // 2; t = np.sqrt(rng.rand(m)) * 540 * (2 * np.pi) / 360
        d1 = np.stack([-np.cos(t) * t + rng.rand(m) * 0.5, np.sin(t) * t + rng.rand(m) * 0.5], 1)
        x = np.concatenate([d1, -d1]) / 3 + rng.randn(2 * m, 2) * 0.1; x = 0.65 * x[rng.permutation(2 * m)]
    else:
        raise ValueError(ds)
    return torch.tensor(x, dtype=torch.float32)

# ----------------------------------------------------------------------------- network (same interface as core.MLP)
class MLP(nn.Module):
    def __init__(s, h=512, L=4):
        super().__init__(); ls = [nn.Linear(2 + 32, h), nn.SiLU()]
        for _ in range(L - 1): ls += [nn.Linear(h, h), nn.SiLU()]
        s.f = nn.Sequential(*ls, nn.Linear(h, 2))
        s.register_buffer('fr', torch.exp(torch.linspace(0, math.log(1000), 16)))
    def forward(s, x, c):
        e = c[:, None] * s.fr[None]; return s.f(torch.cat([x, torch.sin(e), torch.cos(e)], 1))

def loss_flow(m, x1):
    x0 = torch.randn_like(x1); t = torch.rand(len(x1), device=x1.device)
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1; return ((m(xt, t) - (x1 - x0)) ** 2).mean()

def loss_diff(m, x, sd=1.0):
    s = torch.exp(torch.randn(len(x), device=x.device) * 1.2 - 1.2)[:, None]; u = x + s * torch.randn_like(x)
    cs = sd**2 / (s**2 + sd**2); co = s * sd / (s**2 + sd**2).sqrt(); ci = 1 / (s**2 + sd**2).sqrt()
    D = cs * u + co * m(ci * u, (s.log() / 4)[:, 0]); w = (s**2 + sd**2) / (s * sd) ** 2
    return (w * (D - x) ** 2).mean()

def train(ds, kind, a, dev, log):
    torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed + (0 if kind == 'flow' else 1))
    m = MLP(a.width, a.depth).to(dev); ema = MLP(a.width, a.depth).to(dev); ema.load_state_dict(m.state_dict()); ema.requires_grad_(False)
    o = torch.optim.Adam(m.parameters(), a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, a.iters) if a.cosine else None
    lf = loss_flow if kind == 'flow' else loss_diff; t0 = time.time(); run = 0.
    for i in range(a.iters):
        x = data(ds, a.bs, seed=rng.randint(2**31 - 1)).to(dev)
        l = lf(m, x); o.zero_grad(set_to_none=True); l.backward(); o.step()
        if sch: sch.step()
        with torch.no_grad():
            d = min(a.ema, (1 + i) / (10 + i))
            for pe, pm in zip(ema.parameters(), m.parameters()): pe.lerp_(pm, 1 - d)
        run = 0.99 * run + 0.01 * l.item() if i else l.item()
        if i % max(1, a.iters // 10) == 0 or i == a.iters - 1:
            log(f'{ds} {kind} it {i:6d} loss(ema-avg) {run:.4f}  {time.time() - t0:.0f}s')
    cpu = lambda net: {k: v.detach().cpu() for k, v in net.state_dict().items()}
    return cpu(ema), cpu(m)

# ----------------------------------------------------------------------------- samplers (VE denoiser, as core.py)
def den_flow(m):
    def D(u, s):
        s = torch.as_tensor(s, dtype=torch.float32, device=u.device); t = 1 / (1 + s); xt = t * u
        return xt + (1 - t) * m(xt, t.expand(u.shape[0]))
    return D

def den_diff(m, sd=1.0):
    def D(u, s):
        s = torch.as_tensor(s, dtype=torch.float32, device=u.device); cs = sd**2 / (s**2 + sd**2)
        co = s * sd / (s**2 + sd**2).sqrt(); ci = 1 / (s**2 + sd**2).sqrt()
        return cs * u + co * m(ci * u, (s.log() / 4).expand(u.shape[0]))
    return D

def rho_grid(n, rho=7.0, smax=A0, smin=SMIN):
    i = torch.arange(n + 1) / n; return (smax ** (1 / rho) + i * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho

def euler(D, z, grid):
    u = grid[0] * z
    for k in range(len(grid) - 1):
        d = D(u, grid[k]); u = d + (grid[k + 1] / grid[k]) * (u - d)
    return u

def rk4_logsig(D, z, K):   # du/dlam = u - D(u, e^lam), lam: ln 80 -> ln 0.002
    lam = torch.linspace(math.log(A0), math.log(SMIN), K + 1).tolist(); u = A0 * z
    f = lambda u, l: u - D(u, math.exp(l))
    for k in range(K):
        l, h = lam[k], lam[k + 1] - lam[k]
        k1 = f(u, l); k2 = f(u + h / 2 * k1, l + h / 2); k3 = f(u + h / 2 * k2, l + h / 2); k4 = f(u + h * k3, l + h)
        u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return u

def dopri5_logsig(D, z, tol=1e-6):
    try: from torchdiffeq import odeint
    except ImportError: return None
    lam = torch.tensor([math.log(A0), math.log(SMIN)], dtype=torch.float32, device=z.device)
    return odeint(lambda l, u: u - D(u, torch.exp(l)), A0 * z, lam, method='dopri5', rtol=tol, atol=tol)[-1]

def rk4_flow_native(m, z, K):
    x = z; h = 1.0 / K
    v = lambda x, t: m(x, torch.full((len(x),), t, device=x.device))
    for k in range(K):
        t = k * h; k1 = v(x, t); k2 = v(x + h / 2 * k1, t + h / 2); k3 = v(x + h / 2 * k2, t + h / 2); k4 = v(x + h * k3, t + h)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x

# ----------------------------------------------------------------------------- metrics (no MMD: our sampler trains on it)
def w2_exact(x, y):   # exact OT between equal-size empirical measures
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    try:
        import ot; C = ot.dist(x, y); return float(np.sqrt(ot.emd2([], [], C, numItermax=10**8)))
    except ImportError:
        from scipy.optimize import linear_sum_assignment; from scipy.spatial.distance import cdist
        C = cdist(x, y, 'sqeuclidean'); r, c = linear_sum_assignment(C); return float(np.sqrt(C[r, c].mean()))

def sw2(x, y, nproj=1000, seed=0):   # sliced W2 (equal n): sqrt(mean over directions of 1-D W2^2)
    g = torch.Generator().manual_seed(seed); th = torch.rand(nproj, generator=g) * math.pi
    P = torch.stack([th.cos(), th.sin()], 1).double()
    px = torch.sort(torch.as_tensor(x).double() @ P.T, 0)[0]; py = torch.sort(torch.as_tensor(y).double() @ P.T, 0)[0]
    return float(((px - py) ** 2).mean().sqrt())

def in_support(ds, x):   # checkerboard only: fraction of samples inside the occupied unit squares of [-2,2]^2
    if ds != 'checkerboard': return None
    x = np.asarray(x); ins = (np.abs(x) <= 2).all(1); par = (np.floor(x[:, 0]) + np.floor(x[:, 1])) % 2 == 0   # occupied squares: floor(x1)+floor(x2) even
    return float((ins & par).mean())

@torch.no_grad()
def check(ds, nets, dev, a, log, outdir):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    arch = nets.get('arch')
    if arch is None:   # legacy checkpoint: infer width/depth from the weights
        ws = [v for k, v in nets['flow'].items() if k.startswith('f.') and k.endswith('.weight')]; arch = dict(h=ws[0].shape[0], L=len(ws) - 1)
    n, ns = a.n_eval, a.n_sliced
    tr = data(ds, n, seed=201).numpy(); fl = data(ds, n, seed=301).numpy()
    trs = data(ds, ns, seed=401).numpy(); fls = data(ds, ns, seed=501).numpy()
    res = dict(n_exact=n, n_sliced=ns, arch=arch, floor=dict(w2=w2_exact(tr, fl), sw2=sw2(trs, fls), in_sq=in_support(ds, fl)))
    log(f"[{ds}] floor  W2(n={n}) {res['floor']['w2']:.4f}  SW2(n={ns}) {res['floor']['sw2']:.4f}  in_sq {res['floor']['in_sq']}")
    z = torch.randn(n, 2, generator=torch.Generator().manual_seed(101)).to(dev)
    zs = torch.randn(ns, 2, generator=torch.Generator().manual_seed(102)).to(dev)
    panels = [('data', tr)]
    for kind in ('flow', 'diffusion'):
        m = MLP(**arch).to(dev); m.load_state_dict(nets[kind]); m.eval(); D = den_flow(m) if kind == 'flow' else den_diff(m)
        sols = {'euler100': lambda z: euler(D, z, rho_grid(100)), f'rk4_{a.K}': lambda z: rk4_logsig(D, z, a.K),
                f'rk4_{2 * a.K}': lambda z: rk4_logsig(D, z, 2 * a.K)}
        if kind == 'flow': sols[f'flow_native_rk4_{a.K}'] = lambda z: rk4_flow_native(m, z, a.K)
        out = {}; Y = {}
        for nm, fn in sols.items():
            t0 = time.time(); y = fn(z).cpu().numpy(); Y[nm] = y; conv = nm == f'rk4_{2 * a.K}'   # convergence solve: small n only
            ys = None if conv else fn(zs).cpu().numpy()
            out[nm] = dict(w2=w2_exact(y, tr), sw2=float('nan') if conv else sw2(ys, trs), in_sq=in_support(ds, y), sec=round(time.time() - t0, 1))
        y = dopri5_logsig(D, z)
        if y is not None:
            Y['dopri5'] = y.cpu().numpy(); out['dopri5'] = dict(w2=w2_exact(Y['dopri5'], tr), in_sq=in_support(ds, Y['dopri5']))
        hi = f'rk4_{a.K}'
        pr = lambda p, q: float(np.sqrt(((p - q) ** 2).sum(1).mean()))   # paired RMSE, same noise
        out['rmse_rk4K_vs_rk42K'] = pr(Y[hi], Y[f'rk4_{2 * a.K}'])
        out['rmse_euler100_vs_rk4K'] = pr(Y['euler100'], Y[hi])
        res[kind] = out
        for nm, r in out.items():
            if isinstance(r, dict): log(f"[{ds}] {kind:9s} {nm:22s} W2 {r['w2']:.4f}  SW2 {r.get('sw2', float('nan')):.4f}  in_sq {r['in_sq']}")
        log(f"[{ds}] {kind:9s} paired RMSE rk4_K vs rk4_2K {out['rmse_rk4K_vs_rk42K']:.2e}  euler100 vs rk4_K {out['rmse_euler100_vs_rk4K']:.4f}")
        panels += [(f'{kind} euler100', Y['euler100']), (f'{kind} rk4-{a.K}', Y[hi])]
    json.dump(res, open(f'{outdir}/ref_check.json', 'w'), indent=1)
    fig, ax = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.3))
    for axi, (t, y) in zip(ax, panels):
        axi.scatter(y[:, 0], y[:, 1], s=0.3, alpha=0.4, c='k', rasterized=True); axi.set_title(t, fontsize=9)
        axi.set_xlim(-3, 3); axi.set_ylim(-3, 3); axi.set_aspect('equal'); axi.set_xticks([]); axi.set_yticks([])
    fig.suptitle(f'{ds}: n={n}, same noise for all solvers', fontsize=10); fig.tight_layout(); fig.savefig(f'{outdir}/ref_check.png', dpi=150); plt.close(fig)
    return res

# ----------------------------------------------------------------------------- main
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True, help='output root; writes OUT/{ds}/nets.pt, ref_check.{json,png}')
    p.add_argument('--datasets', default='moons,eight_gaussians,checkerboard,two_spirals')
    p.add_argument('--models', default='flow,diffusion')
    p.add_argument('--iters', type=int, default=20000); p.add_argument('--bs', type=int, default=4096)
    p.add_argument('--lr', type=float, default=1e-3); p.add_argument('--cosine', action='store_true', help='cosine LR decay (default constant, as the FM guide)')
    p.add_argument('--width', type=int, default=512); p.add_argument('--depth', type=int, default=4, help='hidden layers')
    p.add_argument('--ema', type=float, default=0.999); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--eval-only', action='store_true', help='skip training; check OUT/{ds}/nets.pt')
    p.add_argument('--no-eval', action='store_true')
    p.add_argument('--n-eval', type=int, default=5000, help='n for exact W2 (POT emd if installed, else scipy LSA)')
    p.add_argument('--n-sliced', type=int, default=100000, help='n for sliced W2')
    p.add_argument('--K', type=int, default=1000, help='RK4 steps for the high-accuracy solve (2K also run)')
    a = p.parse_args(); dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True); logf = open(f'{a.out}/train_base_log.txt', 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    log(f'== {time.ctime()} args {vars(a)}  torch {torch.__version__}  device {dev}')
    summary = {}
    for ds in a.datasets.split(','):
        d = f'{a.out}/{ds}'; os.makedirs(d, exist_ok=True)
        if a.eval_only:
            nets = torch.load(f'{d}/nets.pt', map_location='cpu')
        else:
            nets = {'arch': dict(h=a.width, L=a.depth), 'raw': {}, 'meta': dict(vars(a), dataset=ds)}
            for kind in a.models.split(','):
                nets[kind], nets['raw'][kind] = train(ds, kind, a, dev, log)
            torch.save(nets, f'{d}/nets.pt'); log(f'saved {d}/nets.pt')
        if not a.no_eval: summary[ds] = check(ds, nets, dev, a, log, d)
    if summary: json.dump(summary, open(f'{a.out}/ref_check_all.json', 'w'), indent=1)
