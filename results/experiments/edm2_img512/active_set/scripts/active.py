"""Restricted (ours3) vs full-history control space on EDM2-S guid-fid, MMD objective: discrete costates / KKT (E3), Hessian + Schur complement from central differences
of exact costate gradients (E4), optimality-guided activation (E5), report. Derivative work: guided nets fp32 (use_fp16 off), TF32 off, deterministic cudnn, math SDPA,
DINOv2 without xFormers (XFORMERS_DISABLED=1), MMD in float64. Objective L(u) = unbiased poly-kernel MMD^2 between the 256 val samples and the 2000-sample bank.
u = [a (n-1): step logits w = w* + Q a, Q orthonormal basis of 1^perp (softmax null direction removed) ; c: all n(n-1)/2 strictly-lower C entries, row-major]."""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

AS = Path(__file__).resolve().parents[1]
X = AS.parent
sys.path.insert(0, str(X / 'scripts'))
import oc_edm2 as oc  # noqa: E402
import design_edm2 as de  # noqa: E402

DEV = 'cuda'
CHUNK = 32
H_FD = 3e-3
STEPS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
E1_BUDGET_S = 1500.0
DECODE_CLAMPED = oc.decode_feats


def decode_feats_noclamp(vae, dino, scale, bias, z):
    """oc.decode_feats without the pixel clamp (smooth objective; used only to separate FD-Hessian machinery error from clamp kinks)."""
    img = vae.decode((z - bias) / scale)['sample']
    img = torch.nn.functional.interpolate(img, size=(224, 224), mode='bicubic', antialias=True, align_corners=False)
    img = (img - oc.MEAN.to(img.device)) / oc.STD.to(img.device)
    return torch.nn.functional.normalize(dino(img).float(), dim=-1)


def hvp_check(ctx, sp, u, data, bank):
    """Double-backward Hv vs central differences of costate gradients, with the clamped (true) and clamp-free decoder."""
    v = torch.randn(len(u), generator=torch.Generator().manual_seed(0), dtype=torch.float64).to(DEV)
    v /= v.norm()
    f = ctx['feat']
    with torch.no_grad():
        img = f.vae.decode((sp_z(ctx, sp, u, data) - f.bias) / f.scale)['sample']
    out = dict(pixel_frac_outside_01=float(((img < 0) | (img > 1)).float().mean()))
    for clamp in (True, False):
        oc.decode_feats = DECODE_CLAMPED if clamp else decode_feats_noclamp
        try:
            _, hv = hvp_double_backward(ctx, sp, u, data, bank, v)
        except torch.OutOfMemoryError:
            hv = None
        torch.cuda.empty_cache()
        for h in (1e-2, H_FD, 1e-3):
            hvf = (full_grad(ctx, sp, u + h * v, data, bank, chunk=2)[1] - full_grad(ctx, sp, u - h * v, data, bank, chunk=2)[1]) / (2 * h)
            out[f'clamp{int(clamp)}_h{h}'] = dict(rel_fd_vs_double_backward=rel(hvf, hv) if hv is not None else None, vHv_fd=float(v @ hvf), vHv_db=float(v @ hv) if hv is not None else None)
    oc.decode_feats = DECODE_CLAMPED
    return out


def sp_z(ctx, sp, u, data):
    sig, C = sp.controls(u)
    return forward_traj(ctx, data[0], data[1], sig.float(), C.float())[0]


def exact_mode(ctx, on):
    """on: fp32 nets, TF32 off, deterministic cudnn (derivative work); off: the design settings (fp16 nets, torch default TF32 flags)."""
    for m in (ctx['net'], ctx['gnet']):
        m.use_fp16 = not on
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = not on
    torch.backends.cudnn.deterministic = on
    torch.backends.cudnn.benchmark = False


def load_ctl(name):
    return json.load(open(name if name.endswith('.json') else oc.CONTROLS / f'{name}.json'))


def ddim_ctl(n):
    w0, C0, _ = oc.init_params('ddim', n)
    return dict(dt=np.exp(w0).tolist(), C=C0.tolist())


class Space:
    """Independent controls u around a control: a (step logits in 1^perp) and every strictly-lower C entry; active = the family's free entries."""

    def __init__(self, ctl, family='ours3'):
        n = len(ctl['dt'])
        self.n = n
        self.w0 = torch.tensor(np.log(np.asarray(ctl['dt'], dtype=np.float64)), device=DEV)
        q = np.linalg.qr(np.concatenate([np.ones((n, 1)), np.eye(n)[:, :n - 1]], 1))[0]
        self.Q = torch.tensor(q[:, 1:], device=DEV)
        self.idx = [(i, j) for i in range(n) for j in range(i)]
        self.rows = torch.tensor([i for i, _ in self.idx], device=DEV)
        self.cols = torch.tensor([j for _, j in self.idx], device=DEV)
        C = np.asarray(ctl['C'], dtype=np.float64)
        self.u0 = torch.tensor(np.concatenate([np.zeros(n - 1), [C[i, j] for i, j in self.idx]]), device=DEV)
        m = de.family_mask(family, n).cpu().numpy()
        self.active = np.array([True] * (n - 1) + [bool(m[i, j]) for i, j in self.idx])
        self.names = [f'a{k}' for k in range(n - 1)] + [f'C[{i},{j}]' for i, j in self.idx]

    def controls(self, u):
        sig = oc.sigmas_from_w(self.w0 + self.Q @ u[:self.n - 1])
        C = torch.zeros(self.n, self.n, dtype=u.dtype, device=DEV).index_put((self.rows, self.cols), u[self.n - 1:])
        return sig, C


@torch.no_grad()
def forward_traj(ctx, noise, labels, sig, C):
    """Same ops as oc.rollout; also returns the states x_k and denoiser outputs D_k for the costate pass."""
    x = noise * sig[0]
    xs, ds = [], []
    for i in range(len(sig) - 1):
        xs.append(x)
        ds.append(oc.guided(ctx['net'], ctx['gnet'], ctx['w'], x, sig[i], labels))
        wts = torch.cat([C[i, :i], (1.0 - C[i, :i].sum()).view(1)])
        dhat = sum(wts[j] * ds[j] for j in range(i + 1))
        r = sig[i + 1] / sig[i]
        x = r * x + (1.0 - r) * dhat
    return x, xs, ds


def costate_chunk(ctx, noise, labels, sig, C, xs, ds, lam):
    """Discrete adjoint on the augmented state (x_k, D_0..D_{k-1}): H_k = lam_{k+1}.x_{k+1} + mu_k.D_k; returns dL/dsig, dL/dC and per-step dH_k/dsig."""
    n = len(sig) - 1
    sig_l = sig.clone().requires_grad_(True)
    C_l = C.clone().requires_grad_(True)
    mu = [torch.zeros_like(d) for d in ds]
    gsig, gC, hstep = torch.zeros_like(sig), torch.zeros_like(C), torch.zeros(n, n + 1, device=DEV)
    for k in reversed(range(n)):
        xk = xs[k].clone().requires_grad_(True)
        hist = [ds[j].clone().requires_grad_(True) for j in range(k)]
        with torch.enable_grad():
            dk = oc.guided(ctx['net'], ctx['gnet'], ctx['w'], xk, sig_l[k], labels)
            wts = torch.cat([C_l[k, :k], (1.0 - C_l[k, :k].sum()).view(1)])
            alld = hist + [dk]
            dhat = sum(wts[j] * alld[j] for j in range(k + 1))
            r = sig_l[k + 1] / sig_l[k]
            ham = (lam * (r * xk + (1.0 - r) * dhat)).sum() + (mu[k] * dk).sum()
            gr = torch.autograd.grad(ham, [xk, sig_l, C_l] + hist, allow_unused=True)
        lam = gr[0]
        gsig += gr[1]
        hstep[k] = gr[1]
        if gr[2] is not None:
            gC += gr[2]
        for j in range(k):
            mu[j] += gr[3 + j]
    gsig[0] += (lam * noise).sum()
    return gsig, gC, hstep


def costate_grad(ctx, sp, u, data, lam_phi, trajs=None, chunk=CHUNK):
    """dL/du given the feature costate lam_phi = dL/dphi (batch-coupled MMD): terminal costate by vjp through decode+DINO, then the step costates."""
    u_l = u.detach().clone().requires_grad_(True)
    sig64, C64 = sp.controls(u_l)
    sig, C = sig64.detach().float(), C64.detach().float()
    gsig = torch.zeros(len(sig), dtype=torch.float64, device=DEV)
    gC = torch.zeros(sp.n, sp.n, dtype=torch.float64, device=DEV)
    hstep = torch.zeros(sp.n, sp.n + 1, dtype=torch.float64, device=DEV)
    for c, i in enumerate(range(0, len(data[0]), chunk)):
        t = trajs[c] if trajs is not None else forward_traj(ctx, data[0][i:i + chunk], data[1][i:i + chunk], sig, C)
        zc = t[0].clone().requires_grad_(True)
        with torch.enable_grad():
            lamN, = torch.autograd.grad(ctx['feat'](zc, grad=True, chunk=2), zc, lam_phi[i:i + chunk].float())
        gs, gc, hs = costate_chunk(ctx, data[0][i:i + chunk], data[1][i:i + chunk], sig, C, t[1], t[2], lamN)
        gsig += gs.double()
        gC += gc.double()
        hstep += hs.double()
    with torch.enable_grad():
        g, = torch.autograd.grad((sig64 * gsig).sum() + (C64 * gC).sum(), u_l)
    return g.detach(), dict(gsig=gsig, gC=gC, hstep=hstep)


def full_grad(ctx, sp, u, data, bank, chunk=CHUNK):
    """(L, dL/du, aux): exact gradient of the batch-coupled MMD^2 objective by discrete costates."""
    sig64, C64 = sp.controls(u)
    sig, C = sig64.float(), C64.float()
    trajs = [forward_traj(ctx, data[0][i:i + chunk], data[1][i:i + chunk], sig, C) for i in range(0, len(data[0]), chunk)]
    phi = ctx['feat'](torch.cat([t[0] for t in trajs])).double().requires_grad_(True)
    with torch.enable_grad():
        L = oc.mmd2(phi, bank)
        lam_phi, = torch.autograd.grad(L, phi)
    g, aux = costate_grad(ctx, sp, u, data, lam_phi, trajs, chunk)
    aux['lam_phi'] = lam_phi
    return float(L), g, aux


def objective(ctx, sp, u, data, bank, chunk=CHUNK):
    sig, C = sp.controls(u)
    z = torch.cat([forward_traj(ctx, data[0][i:i + chunk], data[1][i:i + chunk], sig.float(), C.float())[0] for i in range(0, len(data[0]), chunk)])
    return float(oc.mmd2(ctx['feat'](z).double(), bank))


def autograd_lin(ctx, sp, u, data, lam_phi):
    """Reference: plain autograd of lam_phi . phi(u) through oc.rollout (checkpointed) + decode + DINO."""
    u_l = u.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        sig, C = sp.controls(u_l)
        z = oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], data[0], data[1], sig.float(), C.float(), grad=True)
        g, = torch.autograd.grad((ctx['feat'](z, grad=True, chunk=2).double() * lam_phi).sum(), u_l)
    return g


def hvp_double_backward(ctx, sp, u, data, bank, v):
    """(g, Hv) by double backward through the un-checkpointed rollout + decode + DINO (small batch only)."""
    u_l = u.detach().clone().requires_grad_(True)
    f = ctx['feat']
    with torch.enable_grad():
        sig, C = sp.controls(u_l)
        z = oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], data[0], data[1], sig.float(), C.float())
        L = oc.mmd2(oc.decode_feats(f.vae, f.dino, f.scale, f.bias, z).double(), bank)
        g, = torch.autograd.grad(L, u_l, create_graph=True)
        hv, = torch.autograd.grad((g * v).sum(), u_l)
    return g.detach(), hv.detach()


def rel(a, b):
    return float((a - b).norm() / max(float(b.norm()), 1e-300))


def setup(n, ctl_name=None, family='ours3'):
    ctx = oc.load_ctx(DEV)
    fp16 = [ctx['net'].use_fp16, ctx['gnet'].use_fp16]
    exact_mode(ctx, True)
    val = de.load_split(ctx, oc.REFS, 'val')
    bank = torch.load(f'{oc.REFS}/bank.pt')['feats'].to(DEV).double()
    sp = Space(load_ctl(ctl_name or f'mmd_N{n}'), family)
    return ctx, val, bank, sp, fp16


def smoke(a):
    """<=10 min validation on mmd_N4: trajectory match, costate vs autograd, FD checks, double-backward HVP vs FD of costate gradients, timing, design flags."""
    t0 = time.time()
    ctx, val, bank, sp, fp16 = setup(4)
    out = dict(nets_use_fp16_default=fp16)
    u = sp.u0
    with sdpa_kernel(SDPBackend.MATH):
        b8 = (val[0][:8], val[1][:8])
        sig, C = sp.controls(u)
        z_ref = oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], b8[0], b8[1], sig.float(), C.float())
        out['traj_vs_rollout_maxabs'] = float((forward_traj(ctx, b8[0], b8[1], sig.float(), C.float())[0] - z_ref).abs().max())
        L8, g8, aux = full_grad(ctx, sp, u, b8, bank, chunk=4)
        g8a = autograd_lin(ctx, sp, u, b8, aux['lam_phi'])
        out['costate_vs_autograd_rel_B8'] = rel(g8, g8a)
        fd = {}
        for i in [0, 3, sp.names.index('C[3,0]')]:
            e = torch.zeros_like(u)
            e[i] = 1.0
            for h in [1e-3, 1e-4]:
                d = (objective(ctx, sp, u + h * e, b8, bank) - objective(ctx, sp, u - h * e, b8, bank)) / (2 * h)
                fd[f'{sp.names[i]}_h{h}'] = dict(fd=d, costate=float(g8[i]), rel=abs(d - float(g8[i])) / max(abs(float(g8[i])), 1e-300))
        out['fd_grad_B8'] = fd
        v = torch.randn(len(u), generator=torch.Generator().manual_seed(0), dtype=torch.float64).to(DEV)
        v /= v.norm()
        b2 = (val[0][:2], val[1][:2])
        _, g2, _ = full_grad(ctx, sp, u, b2, bank, chunk=2)
        try:
            g2d, hv = hvp_double_backward(ctx, sp, u, b2, bank, v)
            out['double_backward'] = dict(grad_rel_vs_costate=rel(g2, g2d), peak_GB=torch.cuda.max_memory_allocated() / 2**30)
        except torch.OutOfMemoryError as err:
            hv = None
            out['double_backward'] = dict(error=str(err)[:200])
        torch.cuda.empty_cache()
        hfd = {}
        for h in [1e-2, H_FD, 1e-3]:
            hvf = (full_grad(ctx, sp, u + h * v, b2, bank, chunk=2)[1] - full_grad(ctx, sp, u - h * v, b2, bank, chunk=2)[1]) / (2 * h)
            L0 = objective(ctx, sp, u, b2, bank)
            vhv_fn = (objective(ctx, sp, u + h * v, b2, bank) - 2 * L0 + objective(ctx, sp, u - h * v, b2, bank)) / h ** 2
            hfd[str(h)] = dict(hv_fd_rel_vs_double_backward=rel(hvf, hv) if hv is not None else None, vHv_fd_grad=float(v @ hvf), vHv_second_diff_L=vhv_fn)
        out['hvp_B2'] = hfd
        b32 = (val[0][:32], val[1][:32])
        torch.cuda.synchronize()
        t1 = time.time()
        full_grad(ctx, sp, u, b32, bank)
        torch.cuda.synchronize()
        t2 = time.time()
        objective(ctx, sp, u, b32, bank)
        torch.cuda.synchronize()
        out.update(t_grad32_s=t2 - t1, t_obj32_s=time.time() - t2, peak_GB=torch.cuda.max_memory_allocated() / 2**30)
    print(json.dumps(out, indent=1), flush=True)
    json.dump(out, open(AS / 'smoke.json', 'w'), indent=1)
    exact_mode(ctx, False)
    r = de.main(de.Args(name='smoke_full_N4', n=4, objective='mmd', family='full', init='ctl:mmd_N4', max_iters=2, val_every_s=0.0, log_time=True,
                        test_split='val', out_dir=str(AS / 'smoke')), ctx)
    out['design_smoke'] = dict(n_params=r['n_params'], family=r['family'], log=r['log'], C=r['C'])
    out['wall_s'] = time.time() - t0
    json.dump(out, open(AS / 'smoke.json', 'w'), indent=1)
    print(json.dumps(out['design_smoke']), out['wall_s'], flush=True)


def e3(a):
    """First-order optimality at the restricted optimum via the discrete costates; validation vs autograd and finite differences; descent predictions."""
    n = a.n
    ctx, val, bank, sp, _ = setup(n)
    u = sp.u0
    out = dict(n=n, names=sp.names, active=sp.active.tolist(), control=f'mmd_N{n}', val_best_design_precision=load_ctl(f'mmd_N{n}')['val_best'])
    with sdpa_kernel(SDPBackend.MATH):
        torch.cuda.synchronize()
        t0 = time.time()
        L0, g, aux = full_grad(ctx, sp, u, val, bank)
        torch.cuda.synchronize()
        out['t_grad_s'] = time.time() - t0
        sp0 = Space(ddim_ctl(n))
        Li, gi, _ = full_grad(ctx, sp0, sp0.u0, val, bank)
        b = (val[0][:CHUNK], val[1][:CHUNK])
        gc, _ = costate_grad(ctx, sp, u, b, aux['lam_phi'][:CHUNK])
        out['costate_vs_autograd_rel_chunk32'] = rel(gc, autograd_lin(ctx, sp, u, b, aux['lam_phi'][:CHUNK]))
        A = sp.active
        gn = g.cpu().numpy()
        E = ~A
        fd = {}
        for i in [0, int(np.flatnonzero(A)[n - 1]), int(np.flatnonzero(E)[np.argmax(np.abs(gn[E]))])]:
            e = torch.zeros_like(u)
            e[i] = 1.0
            d = (objective(ctx, sp, u + 1e-3 * e, val, bank) - objective(ctx, sp, u - 1e-3 * e, val, bank)) / 2e-3
            fd[sp.names[i]] = dict(fd=d, costate=float(gn[i]), rel=abs(d - gn[i]) / max(abs(gn[i]), 1e-300))
        out['fd_grad_val256'] = fd
        if n == 4:
            out['hvp_check_B2'] = hvp_check(ctx, sp, u, (val[0][:2], val[1][:2]), bank)
        gE = np.where(E, gn, 0.0)
        dE = -torch.tensor(gE / np.linalg.norm(gE), device=DEV)
        steps = []
        for t in STEPS:
            act = objective(ctx, sp, u + t * dE, val, bank) - L0
            pred = -t * float(np.linalg.norm(gE))
            steps.append(dict(t=t, actual=act, pred_linear=pred, rel_err=abs(act - pred) / abs(pred)))
        out['steps_excluded'] = steps
    ok10 = [s['t'] for s in steps if s['rel_err'] <= 0.1]
    ok50 = [s['t'] for s in steps if s['rel_err'] <= 0.5]
    dt_l = torch.tensor(load_ctl(f'mmd_N{n}')['dt'], dtype=torch.float64, device=DEV).requires_grad_(True)
    with torch.enable_grad():
        sig = torch.cat([torch.full((1,), oc.LOG_MAX, dtype=torch.float64, device=DEV), oc.LOG_MAX + torch.cumsum(dt_l, 0) * (oc.LOG_MIN - oc.LOG_MAX)]).exp()
        gdt, = torch.autograd.grad((sig * aux['gsig']).sum(), dt_l)
    gdt = gdt.cpu().numpy()
    out.update(L0=L0, g=gn.tolist(), g_init_ddim=gi.cpu().numpy().tolist(), L_init_ddim=Li, gC=aux['gC'].cpu().numpy().tolist(), gsig=aux['gsig'].cpu().numpy().tolist(),
               hamiltonian_step_dsig=aux['hstep'].cpu().numpy().tolist(), g_dt=gdt.tolist(), kkt_simplex_residual=float(np.linalg.norm(gdt - gdt.mean())), simplex_multiplier=float(gdt.mean()),
               norm_g_active=float(np.linalg.norm(gn[A])), norm_g_excluded=float(np.linalg.norm(gn[E])), norm_g_active_C=float(np.linalg.norm(gn[A][n - 1:])),
               norm_g_init_ddim_active=float(np.linalg.norm(np.asarray(gi.cpu())[A])), lin_radius_10pct=max(ok10) if ok10 else None, lin_radius_50pct=max(ok50) if ok50 else None)
    json.dump(out, open(AS / f'e3_N{n}.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ('g_init_ddim', 'gC', 'hamiltonian_step_dsig', 'gsig')}), flush=True)


def hcols(a):
    """Hessian columns H e_i = (g(u + h e_i) - g(u - h e_i)) / 2h from exact costate gradients."""
    n = a.n
    ctx, val, bank, sp, _ = setup(n)
    cols = [int(c) for c in a.cols.split(',')]
    res, ts = [], []
    with sdpa_kernel(SDPBackend.MATH):
        for i in cols:
            torch.cuda.synchronize()
            t0 = time.time()
            e = torch.zeros_like(sp.u0)
            e[i] = H_FD
            col = (full_grad(ctx, sp, sp.u0 + e, val, bank)[1] - full_grad(ctx, sp, sp.u0 - e, val, bank)[1]) / (2 * H_FD)
            torch.cuda.synchronize()
            res.append(col.cpu().numpy())
            ts.append(time.time() - t0)
            print(f'N{n} col {i} {sp.names[i]} {ts[-1]:.0f}s', flush=True)
    (AS / 'hess').mkdir(exist_ok=True)
    np.savez(AS / 'hess' / f'N{n}_cols{"_".join(map(str, cols))}.npz', cols=np.array(cols), H=np.stack(res, 1), t=np.array(ts), h=H_FD)


def schur_terms(Hs, g, A):
    """Block quantities at a point with active set A: reduced gradient r_E, Schur complement S, Newton decreases (local, second-order model)."""
    E = ~A
    HAA, HAE, HEE = Hs[np.ix_(A, A)], Hs[np.ix_(A, E)], Hs[np.ix_(E, E)]
    S = HEE - HAE.T @ np.linalg.solve(HAA, HAE)
    rE = g[E] - HAE.T @ np.linalg.solve(HAA, g[A])
    return HAA, S, rE


def e4_analysis(n):
    r3 = json.load(open(AS / f'e3_N{n}.json'))
    g, A = np.array(r3['g']), np.array(r3['active'])
    names = r3['names']
    H = np.full((len(g), len(g)), np.nan)
    t_h = 0.0
    for f in glob.glob(str(AS / 'hess' / f'N{n}_cols*.npz')):
        z = np.load(f)
        H[:, z['cols']] = z['H']
        t_h += float(z['t'].sum())
    assert not np.isnan(H).any(), 'missing Hessian columns'
    Hs = (H + H.T) / 2
    E = ~A
    HAA, S, rE = schur_terms(Hs, g, A)
    ev, evec = np.linalg.eigh(Hs)
    eA, eS = np.linalg.eigvalsh(HAA), np.linalg.eigvalsh(S)
    near = [dict(eig=float(ev[k]), loadings={names[i]: round(float(evec[i, k]), 3) for i in np.argsort(-np.abs(evec[:, k]))[:4]}) for k in range(len(ev)) if abs(ev[k]) < 1e-3 * np.abs(ev).max()]
    sd = np.diag(S)
    per = {nm: dict(r=float(r), S_ee=float(s), pred_decrease=float(r * r / (2 * s)) if s > 0 else None) for nm, r, s in zip(np.array(names)[E], rE, sd)}
    dE = -np.where(E, g, 0.0) / np.linalg.norm(g[E])
    quad = [dict(t=s['t'], actual=s['actual'], linear=s['pred_linear'], quadratic=s['pred_linear'] + 0.5 * s['t'] ** 2 * float(dE @ Hs @ dE)) for s in r3['steps_excluded']]
    out = dict(n=n, h_fd=H_FD, hessian_gpu_s=t_h, asymmetry_rel=float(np.linalg.norm(H - H.T) / np.linalg.norm(H)), H=Hs.tolist(), eig_H=ev.tolist(),
               cond_H=float(np.abs(ev).max() / np.abs(ev).min()), eig_HAA=eA.tolist(), cond_HAA=float(np.abs(eA).max() / np.abs(eA).min()), HAA_min_eig=float(eA.min()),
               S=S.tolist(), eig_S=eS.tolist(), S_min_eig=float(eS.min()), S_cond=float(np.abs(eS).max() / np.abs(eS).min()),
               pred_A_restricted_newton=float(0.5 * g[A] @ np.linalg.solve(HAA, g[A])), pred_E_schur_reduced=float(0.5 * rE @ np.linalg.solve(S, rE)),
               pred_E_schur_gE=float(0.5 * g[E] @ np.linalg.solve(S, g[E])), pred_full_newton=float(0.5 * g @ np.linalg.solve(Hs, g)),
               newton_step_full=dict(zip(names, (-np.linalg.solve(Hs, g)).tolist())), reduced_gradient_E=dict(zip(np.array(names)[E].tolist(), rE.tolist())),
               per_excluded=per, near_null=near, quadratic_check_excluded=quad, L0=r3['L0'])
    json.dump(out, open(AS / f'e4_N{n}.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ('H', 'S', 'quadratic_check_excluded')}), flush=True)
    return out


def e5(a):
    """E4 assembly, the pre-registered E5 decision, and (if justified) progressive activation at E1-matched compute."""
    n = a.n
    r4 = e4_analysis(n)
    r3 = json.load(open(AS / f'e3_N{n}.json'))
    L0 = r3['L0']
    crit = dict(H_AA_positive_definite=r4['HAA_min_eig'] > 0, S_positive_definite=r4['S_min_eig'] > 0, S_cond_le_1e4=r4['S_cond'] <= 1e4,
                pred_gain_ge_5pct=r4['pred_E_schur_reduced'] >= 0.05 * L0, linear_prediction_validated=r3['lin_radius_10pct'] is not None)
    out = dict(n=n, criteria=crit, justified=all(crit.values()), pred_gain_rel=r4['pred_E_schur_reduced'] / L0)
    cert_s = r3['t_grad_s'] + r4['hessian_gpu_s']
    out.update(certification_gpu_s=cert_s, e1_budget_s=E1_BUDGET_S)
    if not out['justified']:
        out['reason'] = 'failed: ' + ', '.join(k for k, v in crit.items() if not v)
        json.dump(out, open(AS / f'e5_N{n}.json', 'w'), indent=1)
        print(json.dumps(out), flush=True)
        sys.exit(3)
    t_job = time.time()
    ctx, val, bank, sp, _ = setup(n)
    Hs = np.array(r4['H'])
    R = E1_BUDGET_S - cert_s
    out['matched'] = R >= 300
    R = R if out['matched'] else E1_BUDGET_S
    K = min(int((~sp.active).sum()), 3)
    extras, rounds, cur, init = [], [], load_ctl(f'mmd_N{n}'), f'ctl:mmd_N{n}'
    for r in range(1, K + 1):
        family = 'ours3' + ('+' + ','.join(extras) if extras else '')
        exact_mode(ctx, True)
        spr = Space(cur, family)
        t0 = time.time()
        with sdpa_kernel(SDPBackend.MATH):
            L, g, _ = full_grad(ctx, spr, spr.u0, val, bank)
        _, S, rE = schur_terms(Hs, g.cpu().numpy(), spr.active)
        cand = np.array(spr.names)[~spr.active]
        dec = np.where(np.diag(S) > 0, rE ** 2 / (2 * np.diag(S)), -np.inf)
        k = int(np.argmax(dec))
        rounds.append(dict(round=r, L=L, grad_s=time.time() - t0, candidates=dict(zip(cand.tolist(), dec.tolist())), chosen=cand[k], pred_decrease=float(dec[k])))
        if dec[k] < 0.01 * L:
            rounds[-1]['stopped'] = 'best predicted decrease < 1% of L'
            break
        i, j = cand[k][2:-1].split(',')
        extras.append(f'{i}-{j}')
        exact_mode(ctx, False)
        cur = de.main(de.Args(name=f'e5_N{n}_r{r}', method=f'as_e5_N{n}', n=n, objective='mmd', family='ours3+' + ','.join(extras), init=init, budget_s=R / K,
                              val_every_s=60.0, log_time=True, out_dir=str(AS / 'controls')), ctx)
        init = f'ctl:../active_set/controls/e5_N{n}_r{r}'
        rounds[-1].update(val_best=cur['val_best'], family=cur['family'], iters=cur['iters'])
    out.update(rounds=rounds, reopt_budget_s=R, total_gpu_s=cert_s + time.time() - t_job)
    if extras:
        cur.update(name=f'as_e5_N{n}', method=f'as_e5_N{n}', gpu_min=out['total_gpu_s'] / 60, budget_s=R, e5_rounds=rounds)
        json.dump(cur, open(oc.CONTROLS / f'as_e5_N{n}.json', 'w'), indent=1)
    json.dump(out, open(AS / f'e5_N{n}.json', 'w'), indent=1)
    print(json.dumps(out), flush=True)
    if not extras:
        sys.exit(3)


def arms(n):
    return dict([(f'restricted_s{s}', f'mmd_N{n}' if s == 123 else f'as_r3_N{n}_s{s}') for s in (123, 124, 125)] + [(f'full_s{s}', f'as_full_N{n}_s{s}') for s in (123, 124, 125)]
                + [('full_from_restricted', f'as_full_init_N{n}'), ('e5_activation', f'as_e5_N{n}')])


def report(a):
    ctx = oc.load_ctx(DEV)
    val = de.load_split(ctx, oc.REFS, 'val')
    rows = [json.loads(line) for line in open(X / 'results.jsonl') if line.strip()]
    res = {}
    (AS / 'figs').mkdir(exist_ok=True)
    for n in (4, 6):
        rn = {}
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for arm, name in arms(n).items():
            f = oc.CONTROLS / f'{name}.json'
            if not f.exists():
                rn[arm] = dict(control=name, status='missing')
                continue
            p = json.load(open(f))
            sig, C = torch.tensor(p['sigmas'], device=DEV), torch.tensor(p['C'], device=DEV)
            vm = de.evaluate(ctx, val, None, sig, C, None, 64, ['mse'])['mse']
            fr = [r for r in rows if r['method'] == p['method'] and r['seeds'] == '0-49999']
            rn[arm] = dict(control=name, family=p['family'], init=p['init'], seed=p['seed'], val_mmd_init=p['val_init'], val_mmd_best=p['val_best'], best_it=p['best_it'], iters=p['iters'],
                           val_mse=vm, test_mse=p['test_mse'], test_mmd=p['test_mmd'], gpu_min=p['gpu_min'], n_params=p['n_params'],
                           fid50k=fr[-1]['fid'] if fr else None, fd_dinov2_50k=fr[-1]['fd_dinov2'] if fr else None, log=p['log'])
            lg = np.array([[e[0], e[2], e[3] if len(e) > 3 else e[0] * p['s_per_iter']] for e in p['log']], dtype=float)
            best = np.minimum.accumulate(lg[:, 1])
            for k, xs in enumerate((lg[:, 0], lg[:, 2])):
                ax[k].plot(xs, best, label=arm, ls='-' if 'full' in arm else '--' if 'restricted' in arm else ':')
        for k, xl in enumerate(('iteration', 'wall clock s (restricted_s123: it x s/iter, approx)')):
            ax[k].set(xlabel=xl, ylabel='best val MMD^2', yscale='log', title=f'N{n}')
        ax[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(AS / 'figs' / f'convergence_N{n}.png', dpi=120)
        plt.close(fig)
        for grp in ('restricted', 'full'):
            v = [rn[k] for k in rn if k.startswith(grp + '_s') and 'val_mmd_best' in rn[k]]
            fids = [r['fid50k'] for r in v if r['fid50k'] is not None]
            rn[f'{grp}_summary'] = dict(n=len(v), val_mmd_mean=float(np.mean([r['val_mmd_best'] for r in v])) if v else None, val_mmd_std=float(np.std([r['val_mmd_best'] for r in v])) if v else None,
                                        fid_mean=float(np.mean(fids)) if fids else None, fid_std=float(np.std(fids)) if fids else None, n_fid=len(fids))
        for e in ('e3', 'e4', 'e5'):
            f = AS / f'{e}_N{n}.json'
            if f.exists():
                rn[e] = {k: v for k, v in json.load(open(f)).items() if k not in ('H', 'S', 'g_init_ddim', 'gC')}
        if 'e3' in rn:
            r3 = rn['e3']
            fig, ax = plt.subplots(1, 3 if 'e4' in rn else 2, figsize=(15, 4))
            g = np.abs(r3['g'])
            ax[0].bar(range(len(g)), g, color=['tab:blue' if x else 'tab:red' for x in r3['active']])
            ax[0].set(xticks=range(len(g)), yscale='log', title=f'N{n} |dL/du| at restricted optimum (blue active, red excluded)')
            ax[0].set_xticklabels(r3['names'], rotation=90, fontsize=7)
            st = r3['steps_excluded']
            ax[1].loglog([s['t'] for s in st], [abs(s['actual']) for s in st], 'o-', label='|actual dL|')
            ax[1].loglog([s['t'] for s in st], [abs(s['pred_linear']) for s in st], 'k--', label='|linear pred|')
            if 'e4' in rn:
                ax[1].loglog([q['t'] for q in rn['e4']['quadratic_check_excluded']], [abs(q['quadratic']) for q in rn['e4']['quadratic_check_excluded']], 'g:', label='|quadratic pred|')
                for lab, key in (('H', 'eig_H'), ('H_AA', 'eig_HAA'), ('S', 'eig_S')):
                    ax[2].semilogy(np.abs(rn['e4'][key])[::-1], 'o-', label=lab)
                ax[2].set(title='|eigenvalues|', xlabel='index')
                ax[2].legend()
            ax[1].set(xlabel='step t along -g_E/|g_E|', title='first-order prediction, excluded block')
            ax[1].legend()
            fig.tight_layout()
            fig.savefig(AS / 'figs' / f'optimality_N{n}.png', dpi=120)
            plt.close(fig)
        res[f'N{n}'] = rn
    json.dump(res, open(AS / 'results.json', 'w'), indent=1)
    print(json.dumps({k: {a: {m: v.get(m) for m in ('val_mmd_best', 'val_mse', 'fid50k', 'gpu_min')} for a, v in d.items() if isinstance(v, dict) and 'control' in v} for k, d in res.items()}, indent=1), flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['smoke', 'e3', 'hcols', 'e5', 'report'])
    pa.add_argument('--n', type=int, default=4)
    pa.add_argument('--cols', default='')
    a = pa.parse_args()
    assert a.cmd == 'report' or os.environ.get('XFORMERS_DISABLED'), 'set XFORMERS_DISABLED=1 for derivative work'
    dict(smoke=smoke, e3=e3, hcols=hcols, e5=e5, report=report)[a.cmd](a)


if __name__ == '__main__':
    main()
