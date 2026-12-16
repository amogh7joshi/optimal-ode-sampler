"""Analytic Phase C: Levenberg-Marquardt (lm), VarPro+Adam (vpadam) and VarPro+LM (vplm) for terminal-MSE design of the ours3 Adams-form controls at the Adam baseline's wall-clock budget.
Coordinates p = sens_b.Problem's [a (softmax logits minus the null direction), c (free ours3 C entries)] around the Adam baseline's init; the xi block stays 0.
x_N = base(p_rem) + B(p_rem) u is exactly affine in the final-row entries u, so VarPro eliminates u by least squares (thin QR on the stacked system).
NFE = forward-equivalent network evaluations per sample-step: forward 1, jvp tangent 1 per direction, jvp primal 1 per primal computed, checkpointed reverse 3 (recompute + vjp)."""
import argparse
import functools
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

import sens_b
import oc_edm
import sit_common
from design import rollout as sit_design_rollout

DEV = 'cuda'
Z = sens_b.Z
RUNS = Z / 'c_runs'
SIT_DIR = Path(sit_common.ROOT) / 'controlled'


def set_tf32(model, deriv):
    """Derivative passes: TF32 off. Forward-only passes: the Adam baseline's setting (SiT: sit_common turns both on; EDM: PyTorch defaults, matmul off, cuDNN on)."""
    torch.backends.cuda.matmul.allow_tf32 = (not deriv) and model == 'sit'
    torch.backends.cudnn.allow_tf32 = not deriv


def tangent(fn, p, t):
    return torch.func.jvp(fn, (p,), (t,), has_aux=True)[1]


def take(d, idx):
    return d['noise'][idx], (None if d['y'] is None else d['y'][idx]), d['ref'][idx]


def load_data(model):
    if model == 'sit':
        cal = torch.load(sit_common.guided_path(f'{SIT_DIR}/refs_calib.pt'))['calib']
        val = torch.load(sit_common.guided_path(f'{SIT_DIR}/refs_val.pt'))['val']
        tst = torch.load(sit_common.guided_path(f'{sit_common.ROOT}/refs_test.pt'))['test']
        out = [dict(noise=d['noise'][:k], y=d['y'][:k], ref=d['ref'][:k]) for d, k in ((cal, None), (val, 128), (tst, None))]
    else:
        out = [dict(noise=d['noise'], y=None, ref=d['ref']) for d in (torch.load(oc_edm.REFS / f'{s}.pt') for s in ('calib', 'val', 'test'))]
    return [{k: (None if v is None else v.to(DEV)) for k, v in d.items()} for d in out]


def ls_solve(B, r):
    """argmin_u ||B u - r||^2 over the stacked system (B [M, ..., k], r [M, ...]), float64 thin QR, never the normal matrix; returns u and Q."""
    Bs, rs = B.reshape(-1, B.shape[-1]).double(), r.reshape(-1).double()
    Q, R = torch.linalg.qr(Bs)
    return torch.linalg.solve_triangular(R, (Q.T @ rs).unsqueeze(1), upper=True).squeeze(1), Q


def adam_name(model, n):
    return f'g1375c4_s_mse_N{n}' if model == 'sit' else f's_mse_N{n}'


class Runner:
    def __init__(self, a, net, data, base):
        self.a, self.model, self.net, self.n = a, a.model, net, a.n
        self.cal, self.val, self.test = data
        self.prob = sens_b.Problem(a.model, net, a.n, base)
        assert float(base[2].abs().max()) == 0.0
        nt = a.n - 1
        self.fin = [nt + k for k, (i, j) in enumerate(self.prob.idx) if i == a.n - 1]
        self.fj = [j for i, j in self.prob.idx if i == a.n - 1]
        self.c0fin = torch.stack([self.prob.C0[a.n - 1, j] for j in self.fj])
        self.tb = self.prob.blocks['T'] + self.prob.blocks['B']
        self.rem = [c for c in self.tb if c not in self.fin]
        self.p = self.prob.p0()
        self.nfe, self.log, self.best, self.vmap_ok = 0, [], None, True
        self.t0 = self.deadline = None
        self.ebatch = 128 if a.model == 'sit' else 256
        self.tm = dict(jac=0.0, fwd=0.0, val=0.0, step=0.0)

    def split_wc(self, w, C, x0, y, grad=False):
        """(x_N, base, B) with x_N = base + B u, B[..., k] = h (e_{j_k} - e_{N-1}) the final-row columns (SiT: h = dt_{N-1}, e = v; EDM: h = 1 - s_N/s_{N-1}, e = D)."""
        n, ev = self.n, []
        if self.model == 'sit':
            dt = torch.softmax(w, 0)
            t = torch.cat([torch.zeros(1, device=w.device, dtype=w.dtype), torch.cumsum(dt, 0)[:-1]])
            x = x0
            for i in range(n):
                ev.append(checkpoint(sit_common.velocity, self.net, x, t[i], y, use_reentrant=False) if grad else sit_common.velocity(self.net, x, t[i], y))
                if i < n - 1:
                    wts = torch.cat([C[i, :i], (1.0 - C[i, :i].sum()).view(1)])
                    x = x + dt[i] * sum(wts[j] * ev[j] for j in range(i + 1))
            h = dt[n - 1]
        else:
            sig = oc_edm.sigmas_from_w(w)
            x = x0 * sig[0]
            for i in range(n):
                ev.append(checkpoint(oc_edm.denoise, self.net, x, sig[i], use_reentrant=False) if grad else oc_edm.denoise(self.net, x, sig[i]))
                if i < n - 1:
                    wts = torch.cat([C[i, :i], (1.0 - C[i, :i].sum()).view(1)])
                    r = sig[i + 1] / sig[i]
                    x = r * x + (1.0 - r) * sum(wts[j] * ev[j] for j in range(i + 1))
            keep = sig[n] / sig[n - 1]
            h, x = 1.0 - keep, keep * x
        base = x + h * ev[-1]
        B = torch.stack([h * (ev[j] - ev[-1]) for j in self.fj], -1)
        u = torch.stack([C[n - 1, j] for j in self.fj])
        return base + (B * u).sum(-1), base, B

    def xn_aux(self, p, x0, y):
        w, C, _ = self.prob.unpack(p)
        xN, _, B = self.split_wc(w, C, x0, y)
        return xN, B

    def jac(self, p, x0, y, dirs):
        """x_N, B and J = d x_N / d p[dirs] as [b*D, k] float64 (forward mode, fp32 with TF32 off, math SDPA); vmap over tangents (one primal per chunk), per-direction loop fallback."""
        t_start = time.time()
        set_tf32(self.model, True)
        fn = functools.partial(self.xn_aux, x0=x0, y=y)
        T = torch.eye(self.prob.P, device=DEV)[dirs]
        b, k = len(x0), len(dirs)
        with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
            if self.vmap_ok:
                try:
                    J = torch.func.vmap(functools.partial(tangent, fn, p), chunk_size=self.a.chunk)(T)
                    xN, B = fn(p)
                    self.nfe += b * self.n * (k + math.ceil(k / self.a.chunk) + 1)
                except Exception as ex:
                    print('vmap jvp failed; per-direction loop fallback:', repr(ex)[:400], flush=True)
                    self.vmap_ok = False
            if not self.vmap_ok:
                cols = []
                for t in T:
                    xN, col, B = torch.func.jvp(fn, (p,), (t,), has_aux=True)
                    cols.append(col)
                J = torch.stack(cols)
                self.nfe += b * self.n * 2 * k
        set_tf32(self.model, False)
        torch.cuda.synchronize()
        self.tm['jac'] += time.time() - t_start
        return xN, B, J.reshape(k, -1).double().T

    @torch.no_grad()
    def fwd(self, p, d, idx=None, refit=False):
        """Mean squared terminal error on d[idx]; refit = reduced VarPro objective (final row re-solved by LS on these samples). Returns (f, u_absolute)."""
        t_start = time.time()
        w, C, _ = self.prob.unpack(p)
        idx = torch.arange(len(d['noise']), device=DEV) if idx is None else idx
        bases, Bs, refs, xs = [], [], [], []
        for s in range(0, len(idx), self.ebatch):
            x0, y, ref = take(d, idx[s:s + self.ebatch])
            xN, base, B = self.split_wc(w, C, x0, y)
            xs.append(xN)
            bases.append(base)
            Bs.append(B)
            refs.append(ref.reshape(xN.shape))
        self.nfe += len(idx) * self.n
        xN, base, B, ref = torch.cat(xs), torch.cat(bases), torch.cat(Bs), torch.cat(refs)
        u = torch.stack([C[self.n - 1, j] for j in self.fj])
        if refit:
            u = ls_solve(B, ref - base)[0].float()
            xN = base + (B * u).sum(-1)
        self.tm['fwd'] += time.time() - t_start
        return float((xN - ref).double().pow(2).mean()), u

    def evaluate(self, it, extra):
        t_start = time.time()
        f_val = self.fwd(self.p, self.val)[0]
        self.tm['val'] += time.time() - t_start
        rec = dict(it=it, t=time.time() - self.t0, nfe=self.nfe, val=f_val, **extra)
        self.log.append(rec)
        if self.best is None or f_val < self.best['val']:
            self.best = dict(val=f_val, it=it, t=rec['t'], nfe=self.nfe, p=self.p.clone())
        print(self.a.name, json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)

    def running(self):
        return time.time() - self.t0 < self.a.budget_s and time.time() < self.deadline

    def run_lm(self, varpro):
        a = self.a
        dirs = self.rem if varpro else self.tb
        lam, nu, it = a.lam0, 2.0, 0
        gen = torch.Generator().manual_seed(a.seed)
        ncal = len(self.cal['noise'])
        while self.running():
            perm = torch.randperm(ncal, generator=gen).to(DEV)
            mb, ck = perm[:a.mb], perm[a.mb:a.mb + a.check_n]
            x0, y, ref = take(self.cal, mb)
            xN, B, J = self.jac(self.p, x0, y, dirs)
            e = (xN - ref.reshape(xN.shape)).reshape(-1).double()
            if varpro:
                Bs = B.reshape(-1, B.shape[-1]).double()
                delta, Q = ls_solve(B, -e.view(xN.shape))
                e = e + Bs @ delta
                self.p[self.fin] += delta.float()
                J = J - Q @ (Q.T @ J)
            m = e.numel()
            JtJ, g = J.T @ J / m, J.T @ e / m
            f_mb = float(e.pow(2).mean())
            f0, _ = self.fwd(self.p, self.cal, ck, varpro)
            dg = JtJ.diag()
            D = torch.diag(dg.clamp(min=1e-12 * float(dg.max())))
            acc, f1, rho, tries = False, f0, 0.0, 0
            for tries in range(1, a.retries + 1):
                dp = torch.linalg.solve(JtJ + lam * D, -g)
                pred = -float(2.0 * g @ dp + dp @ JtJ @ dp)
                pt = self.p.clone()
                pt[dirs] += dp.float()
                f1, u1 = self.fwd(pt, self.cal, ck, varpro)
                rho = (f0 - f1) / max(pred, 1e-30)
                if rho > a.rho_min:
                    if varpro:
                        pt[self.fin] = u1 - self.c0fin
                    self.p, acc = pt, True
                    lam, nu = max(lam * max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3), 1e-9), 2.0
                    break
                lam, nu = min(lam * nu, 1e9), nu * 2.0
            it += 1
            self.evaluate(it, dict(f_mb=f_mb, f_chk0=f0, f_chk1=f1, lam=lam, rho=rho, acc=acc, tries=tries, dp=float(dp.norm())))
        return it

    def run_vpadam(self):
        """Adam in the baseline's parameterisation (full logits w, masked C; same lr, mb, seed); the final row is the minibatch LS optimum, gradient by the envelope theorem (u* held fixed)."""
        a, n = self.a, self.n
        w = self.prob.w0.clone().requires_grad_(True)
        Cf = self.prob.C0.clone().requires_grad_(True)
        Mrem = oc_edm.mask('ours3', n, device=DEV)
        Mrem[n - 1] = 0.0
        opt = torch.optim.Adam([{'params': [w], 'lr': a.lr_h}, {'params': [Cf], 'lr': a.lr_c}])
        gen = torch.Generator().manual_seed(a.seed)
        ncal, it = len(self.cal['noise']), 0
        while True:
            t_start = time.time()
            idx = torch.randperm(ncal, generator=gen)[:a.mb].to(DEV)
            x0, y, ref = take(self.cal, idx)
            opt.zero_grad(set_to_none=True)
            set_tf32(self.model, not a.vpadam_tf32)
            _, base, B = self.split_wc(w, Cf * Mrem, x0, y, grad=True)
            ref = ref.reshape(base.shape)
            u = ls_solve(B.detach(), ref - base.detach())[0].float()
            loss = (base + (B * u).sum(-1) - ref).pow(2).mean()
            loss.backward()
            opt.step()
            set_tf32(self.model, False)
            self.nfe += a.mb * n * 4
            it += 1
            self.tm['step'] += time.time() - t_start
            done = not self.running()
            if it % 10 == 0 or done:
                with torch.no_grad():
                    C = (Cf * Mrem).detach().clone()
                    C[n - 1, self.fj] = u
                    self.p = self.prob.coords_of((w.detach(), C, self.prob.xi0))
                self.evaluate(it, dict(f_mb=float(loss.detach())))
            if done:
                return it

    def control(self, p):
        w, C, _ = self.prob.unpack(p)
        out = dict(dt=torch.softmax(w, 0).tolist(), C=C.tolist())
        if self.model == 'edm':
            out['sigmas'] = oc_edm.sigmas_from_w(w).tolist()
        return out


def checks(r, adam_triple):
    """Split-form rollout vs production rollout, vmap-jvp vs loop-jvp, and TF32 on/off timing of one Adam-style backward step (mb 32)."""
    out = {}
    x0, y, _ = take(r.cal, torch.arange(4, device=DEV))
    w, C, _ = adam_triple
    set_tf32(r.model, True)
    with torch.no_grad():
        mine = r.split_wc(w, C, x0, y)[0]
        prod = sit_design_rollout(r.net, x0, y, w, C, False) if r.model == 'sit' else oc_edm.rollout(r.net, x0, oc_edm.sigmas_from_w(w), C)
    out['split_vs_production_maxabs'] = float((mine - prod).abs().max())
    dirs = r.tb[:3]
    y2 = None if y is None else y[:2]
    _, _, Ja = r.jac(r.p, x0[:2], y2, dirs)
    out['vmap_ok'] = r.vmap_ok
    if r.vmap_ok:
        r.vmap_ok = False
        _, _, Jb = r.jac(r.p, x0[:2], y2, dirs)
        r.vmap_ok = True
        out['vmap_vs_loop_rel'] = float((Ja - Jb).norm() / Jb.norm())
    idx = torch.arange(32, device=DEV)
    xb, yb, refb = take(r.cal, idx)
    wq = r.prob.w0.clone().requires_grad_(True)
    for flag in (True, True, False, False):
        set_tf32(r.model, not flag)
        torch.cuda.synchronize()
        t_start = time.time()
        z = r.split_wc(wq, r.prob.C0, xb, yb, grad=True)[0]
        (z - refb.reshape(z.shape)).pow(2).mean().backward()
        torch.cuda.synchronize()
        out[f'adam_step_s_tf32_{flag}'] = time.time() - t_start
    set_tf32(r.model, False)
    print('checks', json.dumps(out), flush=True)
    return out


def run_one(a, net, data, t_proc):
    n, xic, ctls, adam_ctl = sens_b.load_controls(a.model, adam_name(a.model, a.n))
    w0, C0, xi0 = ctls['init']
    if a.perturb_seed:
        g = torch.Generator().manual_seed(a.perturb_seed)
        m = oc_edm.mask('ours3', n, device=DEV)
        w0 = w0 + 0.3 * torch.randn(n, generator=g).to(DEV)
        C0 = C0 + 0.1 * torch.randn(n, n, generator=g).to(DEV) * m
    r = Runner(a, net, data, (w0, C0, xi0))
    res = dict(args=vars(a), init=a.init_desc, P_tb=len(r.tb), P_rem=len(r.rem), final_row_cols=r.fj)
    if a.check:
        res['checks'] = checks(r, ctls['trained'])
    set_tf32(a.model, False)
    r.t0 = time.time()
    r.evaluate(0, {})
    r.nfe, r.log[0]['nfe'], r.log[0]['t'], r.best['nfe'], r.best['t'] = 0, 0, 0.0, 0, 0.0
    r.tm = {k: 0.0 for k in r.tm}
    r.t0 = time.time()
    r.deadline = t_proc + a.hard_stop_s
    iters = r.run_vpadam() if a.method.startswith('vpadam') else r.run_lm(a.method == 'vplm')
    t_budget = time.time() - r.t0
    t_start = time.time()
    lim = torch.arange(a.m_final, device=DEV) if a.m_final else None
    adam_p = r.prob.coords_of(ctls['trained'])
    res.update(iters=iters, wall_s=t_budget, hard_stopped=time.time() >= r.deadline, vmap_ok=r.vmap_ok, timing=r.tm, nfe_total=r.nfe, log=r.log,
               best=dict(val=r.best['val'], it=r.best['it'], t=r.best['t'], nfe=r.best['nfe']), control=r.control(r.best['p']),
               test_mse=r.fwd(r.best['p'], r.test, lim)[0], calib_mse=r.fwd(r.best['p'], r.cal, lim)[0],
               adam=dict(test_mse=r.fwd(adam_p, r.test, lim)[0], calib_mse=r.fwd(adam_p, r.cal, lim)[0], val_mse=r.fwd(adam_p, r.val)[0], json_test_mse=adam_ctl['test_mse']))
    res['final_eval_s'] = time.time() - t_start
    RUNS.mkdir(exist_ok=True)
    json.dump(res, open(RUNS / f'{a.name}.json', 'w'))
    if a.save_control:
        meta = dict(name=a.ctl_name, family='ours3', n=a.n, init=a.init_desc, objective='mse', method=a.method, budget_s=a.budget_s, iters=iters, val_best=r.best['val'],
                    test_mse=res['test_mse'], calib_mse=res['calib_mse'], source='analytic/scripts/gn_c.py', **res['control'])
        path = (sens_b.SIT_CTL if a.model == 'sit' else oc_edm.CONTROLS) / f'{a.ctl_name}.json'
        json.dump(meta, open(path, 'w'), indent=1)
    print(a.name, 'done iters', iters, 'best val', round(r.best['val'], 6), 'test', round(res['test_mse'], 6), 'adam test', round(res['adam']['test_mse'], 6),
          'final_eval_s', round(res['final_eval_s'], 1), 'timing', {k: round(v, 1) for k, v in r.tm.items()}, flush=True)


def main():
    t_proc = time.time()
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='sit')
    p.add_argument('--methods', default='lm,vpadam,vplm')
    p.add_argument('--n', type=int, default=4)
    p.add_argument('--budget-s', type=float, default=0.0)
    p.add_argument('--hard-stop-s', type=float, default=2160.0)
    p.add_argument('--mb', type=int, default=32)
    p.add_argument('--check-batch', dest='check_n', type=int, default=0)
    p.add_argument('--chunk', type=int, default=8)
    p.add_argument('--lam0', type=float, default=0.1)
    p.add_argument('--rho-min', type=float, default=1e-3)
    p.add_argument('--retries', type=int, default=6)
    p.add_argument('--lr-h', type=float, default=0.05)
    p.add_argument('--lr-c', type=float, default=0.02)
    p.add_argument('--vpadam-tf32', type=int, default=0)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--perturb-seed', type=int, default=0)
    p.add_argument('--m-final', type=int, default=0)
    p.add_argument('--check', type=int, default=0)
    p.add_argument('--tag', default='')
    a = p.parse_args()
    net = sens_b.load_model(a.model)
    data = load_data(a.model)
    for method in a.methods.split(','):
        b = argparse.Namespace(**vars(a))
        b.method = method
        b.vpadam_tf32 = 1 if method == 'vpadam32' else a.vpadam_tf32
        b.budget_s = a.budget_s or (1800.0 if a.model == 'sit' else 1500.0)
        b.check_n = a.check_n or (64 if a.model == 'sit' else 128)
        b.mb = 32 if method.startswith('vpadam') else (a.mb if a.model == 'sit' else 64)
        b.init_desc = ('euler' if a.model == 'sit' else 'ddim') + (f'+perturb{a.perturb_seed}(logits N(0,0.3^2), C N(0,0.1^2))' if a.perturb_seed else '')
        b.name = f'{a.model}_{method}_N{a.n}{a.tag}'
        b.ctl_name = f'g1375c4_c_{method}_N{a.n}' if a.model == 'sit' else f'c_{method}_N{a.n}'
        b.save_control = not a.tag
        run_one(b, net, data, t_proc)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH]):
        main()
