"""Feedback-control diagnostic on the free ours3 blending coefficients C of open-loop solvers (timesteps fixed).
Exact per-sample gradients by reverse mode through per-sample coefficient copies; calib-optimum refinement (full-batch L-BFGS); closed-loop policy C_k(x) = C*_k + a_k + B_k phi_k(x); per-sample oracle.
Modes: check | grads | opt | cl | oracle. Run from the repo root with SIT_GUIDANCE=g1375c4."""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
sys.path.insert(0, str(HERE.parents[2] / 'results/experiments/sit_xl2' / 'distribution' / 'scripts'))

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

import sens_b
import oc_edm
import sit_common
import dist_common

DEV = 'cuda'
FB = Path('analytic/feedback')
RUNS = FB / 'runs'
FEATS = ['dn1', 'cos1', 'dn2', 'cos2', 'curv', 'enorm', 'xnorm']
NF = len(FEATS)


def load_split(model, split, lim):
    if model == 'sit' and split == 'val':
        d = torch.load(f'{sit_common.ROOT}/controlled/refs_val_g1375c4.pt')['val']
        m = min(lim, len(d['ref']))
        return d['noise'][:m], d['y'][:m], d['ref'][:m].reshape(m, -1)
    return sens_b.load_split(model, split, lim)


class Offsets:
    """Coefficient offsets added to C*: a per-sample table P [M, nb] (open loop) or a + phi_std B^T (closed loop when B is given)."""

    def __init__(self, P=None, a=None, B=None):
        self.P, self.a, self.B = P, a, B

    def offsets(self, i, phi):
        if self.P is not None:
            return self.P
        out = self.a[None].expand(len(phi), -1)
        return out + phi @ self.B.T if self.B is not None else out


class Solver:
    """Adams-form solver at a stored open-loop control; evaluations e_k = v_k (SiT velocity) or D_k (EDM denoiser), update uses e_i + sum_lag C[i,i-lag] (e_{i-lag} - e_i)."""

    def __init__(self, model, net, name):
        self.model, self.net, self.name = model, net, name
        n, xic, ctls, ctl = sens_b.load_controls(model, name)
        assert not xic
        self.n, self.ctl = n, ctl
        w, C, _ = ctls['trained']
        self.prob = sens_b.Problem(model, net, n, ctls['trained'])
        self.idx = self.prob.idx
        msk = oc_edm.mask('ours3', n, device=DEV)
        assert float((C * (1 - msk)).abs().max()) == 0.0
        self.C0 = C
        self.slot = {(i, i - j): k for k, (i, j) in enumerate(self.idx)}
        self.nb = len(self.idx)
        self.names = [f'C{i},{j}' for i, j in self.idx]
        self.step_of = [i for i, j in self.idx]
        if model == 'sit':
            self.dt = torch.softmax(w, 0)
            self.t = torch.cat([torch.zeros(1, device=DEV), torch.cumsum(self.dt, 0)[:-1]])
        else:
            self.sig = oc_edm.sigmas_from_w(w)
        self.mu = torch.zeros(n, NF, device=DEV)
        self.sd = torch.ones(n, NF, device=DEV)

    def evaluate(self, x, i, y):
        if self.model == 'sit':
            return sit_common.velocity(self.net, x, self.t[i], y)
        return oc_edm.denoise(self.net, x, self.sig[i])

    def features(self, i, x, es):
        """Inference-time observables at step i from cached evaluations only (no extra network calls); unavailable lags are 0."""
        m = x.shape[0]
        e = es[i].reshape(m, -1)
        d = e.shape[1]
        en = e.norm(dim=1)
        z = torch.zeros(m, device=x.device)
        cols = [z, z, z, z, z, en / d ** 0.5, x.reshape(m, -1).norm(dim=1) / d ** 0.5]
        if i >= 1:
            p = es[i - 1].reshape(m, -1)
            cols[0], cols[1] = (e - p).norm(dim=1) / en, F.cosine_similarity(e, p, dim=1)
        if i >= 2:
            q = es[i - 2].reshape(m, -1)
            cols[2], cols[3], cols[4] = (e - q).norm(dim=1) / en, F.cosine_similarity(e, q, dim=1), (e - 2 * p + q).norm(dim=1) / en
        return torch.stack(cols, 1)

    def rollout(self, x0, y, coef, grad):
        """Returns x_N (latent shape) and raw features [M, n, NF] along the actual (possibly closed-loop) trajectory."""
        x = x0 if self.model == 'sit' else x0 * self.sig[0]
        es, fs = [], []
        for i in range(self.n):
            es.append(checkpoint(self.evaluate, x, i, y, use_reentrant=False) if grad else self.evaluate(x, i, y))
            phi = self.features(i, x, es)
            fs.append(phi)
            comb = es[i]
            if i >= 1:
                off = coef.offsets(i, (phi - self.mu[i]) / self.sd[i])
                for lag in (1, 2):
                    k = self.slot.get((i, lag))
                    if k is not None:
                        comb = comb + (self.C0[i, i - lag] + off[:, k]).view(-1, *[1] * (x.dim() - 1)) * (es[i - lag] - es[i])
            if self.model == 'sit':
                x = x + self.dt[i] * comb
            else:
                r = self.sig[i + 1] / self.sig[i]
                x = r * x + (1.0 - r) * comb
        return x, torch.stack(fs, 1)


class MMDCtx:
    def __init__(self):
        self.vae, self.dino = sit_common.load_vae(), dist_common.load_dino()
        self.bank = dist_common.bank_feats(self.dino)


def to_dev(v, sl):
    return None if v is None else v[sl].to(DEV)


@torch.no_grad()
def sample(sol, x0, y, coef, chunk):
    zs, fs = [], []
    for b in range(0, len(x0), chunk):
        sl = slice(b, b + chunk)
        z, f = sol.rollout(x0[sl].to(DEV), to_dev(y, sl), coef, False)
        zs.append(z)
        fs.append(f)
    return torch.cat(zs), torch.cat(fs)


def objective(sol, data, coef, chunk, obj, mctx, nbatch=4):
    """Held-out style evaluation (no grad): MSE vs refs always; MMD^2 (unbiased, DINOv2 feats vs teacher bank) on the whole set and on nbatch equal batches for MMD runs."""
    x0, y, ref = data
    z, _ = sample(sol, x0, y, coef, chunk)
    out = dict(mse=float((z.reshape(len(z), -1) - ref.to(DEV)).pow(2).mean()))
    if obj == 'mmd':
        f = dist_common.feats_nograd(mctx.vae, mctx.dino, z)
        out['mmd'] = float(dist_common.mmd2(f, mctx.bank))
        out['mmd_batches'] = [float(dist_common.mmd2(c, mctx.bank)) for c in f.chunk(nbatch)]
    return out


def mmd_costate(sol, x0, y, P, chunk, mctx):
    """dMMD^2/dfeat for the whole batch (features recomputed in the backward chunks, so the chain rule is exact)."""
    zs = []
    with torch.no_grad():
        for b in range(0, len(x0), chunk):
            sl = slice(b, b + chunk)
            zs.append(sol.rollout(x0[sl].to(DEV), to_dev(y, sl), Offsets(P=P[sl]), False)[0])
        f = dist_common.feats_nograd(mctx.vae, mctx.dino, torch.cat(zs))
    f.requires_grad_(True)
    val = dist_common.mmd2(f, mctx.bank)
    return torch.autograd.grad(val, f)[0], float(val)


def per_sample(sol, data, P, chunk, obj, mctx=None):
    """Exact per-sample (loss, gradient wrt the sample's own coefficient offsets).
    mse: l_i = mean_d (x_N^i - ref^i)^2, g_i = dl_i/dC. mmd: g_i = M * J_i^T dMMD^2/dx_N^i so that dMMD^2/dC = mean_i g_i (batch-coupled costate over all M)."""
    x0, y, ref = data
    M = len(x0)
    lam, mval = mmd_costate(sol, x0, y, P, chunk, mctx) if obj == 'mmd' else (None, None)
    ls, gs, fs = [], [], []
    for b in range(0, M, chunk):
        sl = slice(b, b + chunk)
        p = P[sl].detach().clone().requires_grad_(True)
        z, f = sol.rollout(x0[sl].to(DEV), to_dev(y, sl), Offsets(P=p), True)
        l = (z.reshape(len(z), -1) - ref[sl].to(DEV)).pow(2).mean(1)
        tot = l.sum() if obj == 'mse' else (dist_common.feats_grad(mctx.vae, mctx.dino, z) * lam[sl]).sum() * M
        gs.append(torch.autograd.grad(tot, p)[0].detach())
        ls.append(l.detach())
        fs.append(f.detach())
    return torch.cat(ls), torch.cat(gs), torch.cat(fs), mval


class BudgetExceeded(Exception):
    pass


class FullBatch:
    """Full-batch calib objective over shared coefficient offsets c (for L-BFGS), normalised by its value at c = 0; raises BudgetExceeded once the time budget is spent."""

    def __init__(self, sol, data, chunk, obj, mctx, budget_s, max_evals):
        self.sol, self.data, self.chunk, self.obj, self.mctx = sol, data, chunk, obj, mctx
        self.budget_s, self.max_evals, self.t0, self.f0 = budget_s, max_evals, time.time(), None
        self.c = torch.zeros(sol.nb, device=DEV, requires_grad=True)
        self.log = []

    def closure(self):
        el = time.time() - self.t0
        if self.log and (el + el / len(self.log) > self.budget_s or len(self.log) >= self.max_evals):
            raise BudgetExceeded
        t0 = time.time()
        P = self.c.detach()[None].expand(len(self.data[0]), -1)
        l, g, _, mval = per_sample(self.sol, self.data, P, self.chunk, self.obj, self.mctx)
        loss = float(l.mean()) if self.obj == 'mse' else mval
        self.f0 = abs(loss) if self.f0 is None else self.f0
        self.c.grad = g.mean(0) / self.f0
        self.log.append(dict(loss=loss, gnorm=float(g.mean(0).norm()), c=self.c.detach().tolist(), s=time.time() - t0))
        print('closure', len(self.log), self.log[-1], flush=True)
        return torch.tensor(loss / self.f0)


def standardise(sol, data, chunk):
    _, f = sample(sol, data[0], data[1], Offsets(a=torch.zeros(sol.nb, device=DEV)), chunk)
    sol.mu = f.mean(0)
    sd = f.std(0)
    sol.sd = torch.where(sd > 1e-8, sd, torch.ones_like(sd))


def save(obj, name):
    RUNS.mkdir(parents=True, exist_ok=True)
    torch.save(obj, RUNS / name)


def run_grads(a, sol, mctx, tag):
    out = dict(names=sol.names, steps=sol.step_of, feats=FEATS, at=a.at, ctl=sol.ctl.get('C'))
    c = torch.zeros(sol.nb, device=DEV)
    if a.at == 'opt':
        c = torch.tensor(json.load(open(RUNS / f'{tag}_opt.json'))['c_opt'], device=DEV)
    for split in ('calib', 'test'):
        data = load_split(sol.model, split, a.lim)
        t0 = time.time()
        l, g, f, mval = per_sample(sol, data, c[None].expand(len(data[0]), -1), a.chunk, a.obj, mctx)
        out[split] = dict(loss=l.cpu(), grad=g.cpu(), feats=f.cpu(), mmd=mval, s=time.time() - t0)
        print(split, 'M', len(l), 'obj', float(l.mean()) if a.obj == 'mse' else mval, 'gmean', g.mean(0).tolist(), 'gstd', g.std(0).tolist(), f'{time.time() - t0:.0f}s', flush=True)
    save(out, f'{tag}_grads_{a.at}.pt')


def run_opt(a, sol, mctx, tag):
    data = load_split(sol.model, 'calib', a.lim)
    fb = FullBatch(sol, data, a.chunk, a.obj, mctx, a.budget_s, a.max_evals)
    opt = torch.optim.LBFGS([fb.c], lr=1.0, max_iter=10000, max_eval=10000, history_size=20, line_search_fn='strong_wolfe', tolerance_grad=1e-12, tolerance_change=1e-14)
    t0 = time.time()
    try:
        opt.step(fb.closure)
    except BudgetExceeded:
        pass
    best = min(fb.log, key=lambda r: r['loss'])
    res = dict(log=fb.log, c_opt=best['c'], calib_obj_start=fb.log[0]['loss'], calib_obj_opt=best['loss'], gnorm_start=fb.log[0]['gnorm'], gnorm_opt=best['gnorm'],
               test_start=objective(sol, load_split(sol.model, 'test', a.lim), Offsets(a=torch.zeros(sol.nb, device=DEV)), a.chunk, a.obj, mctx),
               test_opt=objective(sol, load_split(sol.model, 'test', a.lim), Offsets(a=torch.tensor(best['c'], device=DEV)), a.chunk, a.obj, mctx), s=time.time() - t0)
    print(json.dumps({k: v for k, v in res.items() if k != 'log'}), flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(RUNS / f'{tag}_opt.json', 'w'))


def run_cl(a, sol, mctx, tag):
    """Fit a (open arm) or a + B (closed arm) by minimising the true calib objective through the rollout (Adam, minibatch, init 0); val-best selection incl. iteration 0 (= C*)."""
    assert a.obj == 'mse' or a.chunk >= a.mb
    cal, val, test = (load_split(sol.model, s, a.lim) for s in ('calib', 'val', 'test'))
    standardise(sol, cal, a.chunk)
    av = torch.zeros(sol.nb, device=DEV, requires_grad=True)
    Bv = torch.zeros(sol.nb, NF, device=DEV, requires_grad=True)
    params = [av] + ([Bv] if a.arm == 'closed' else [])
    coef = Offsets(a=av, B=Bv if a.arm == 'closed' else None)
    opt = torch.optim.Adam(params, lr=a.lr)
    v0 = objective(sol, val, coef, a.chunk, a.obj, mctx)[a.obj]
    best, log = (v0, av.detach().clone(), Bv.detach().clone(), 0), [(0, None, v0)]
    gen = torch.Generator().manual_seed(123)
    t0 = time.time()
    it = 0
    while it < a.iters and time.time() - t0 < a.budget_s:
        ix = torch.randperm(len(cal[0]), generator=gen)[:a.mb]
        opt.zero_grad(set_to_none=True)
        for b in range(0, a.mb, a.chunk):
            sb = ix[b:b + a.chunk]
            z, _ = sol.rollout(cal[0][sb].to(DEV), None if cal[1] is None else cal[1][sb].to(DEV), coef, True)
            if a.obj == 'mse':
                loss = (z.reshape(len(z), -1) - cal[2][sb].to(DEV)).pow(2).mean() * len(sb) / a.mb
            else:
                loss = dist_common.mmd2(dist_common.feats_grad(mctx.vae, mctx.dino, z), mctx.bank) / max(abs(v0), 1e-8)
            loss.backward()
        opt.step()
        it += 1
        if it % a.eval_every == 0:
            v = objective(sol, val, coef, a.chunk, a.obj, mctx)[a.obj]
            log.append((it, float(loss), v))
            print(a.arm, 'it', it, 'loss', float(loss), 'val', v, f'{time.time() - t0:.0f}s', flush=True)
            if v < best[0]:
                best = (v, av.detach().clone(), Bv.detach().clone(), it)
    zero = Offsets(a=torch.zeros(sol.nb, device=DEV))
    fit = Offsets(a=best[1], B=best[2] if a.arm == 'closed' else None)
    res = dict(arm=a.arm, obj=a.obj, iters=it, best_it=best[3], lr=a.lr, mb=a.mb, val_open=v0, val_best=best[0], a=best[1].tolist(), B=best[2].tolist(), feats=FEATS, names=sol.names,
               mu=sol.mu.tolist(), sd=sol.sd.tolist(), log=log, test_openloop=objective(sol, test, zero, a.chunk, a.obj, mctx), test_fit=objective(sol, test, fit, a.chunk, a.obj, mctx),
               calib_openloop=objective(sol, cal, zero, a.chunk, a.obj, mctx), calib_fit=objective(sol, cal, fit, a.chunk, a.obj, mctx), s=time.time() - t0)
    print(json.dumps({k: res[k] for k in ('arm', 'iters', 'best_it', 'val_open', 'val_best', 'test_openloop', 'test_fit', 'calib_openloop', 'calib_fit')}), flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(RUNS / f'{tag}_cl_{a.arm}.json', 'w'))


def run_oracle(a, sol, mctx, tag):
    """Per-sample optimal C on test (uses the teacher refs: NOT admissible): per-sample Adam on per-sample offsets, per-sample best iterate kept (an upper bound on the oracle loss)."""
    data = load_split(sol.model, 'test', a.lim)
    P = torch.zeros(len(data[0]), sol.nb, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([P], lr=a.lr)
    best_l, best_p, hist = None, None, []
    t0 = time.time()
    for k in range(a.iters + 1):
        l, g, _, _ = per_sample(sol, data, P.detach(), a.chunk, 'mse')
        if best_l is None:
            l0, best_l, best_p = l.clone(), l.clone(), P.detach().clone()
        upd = l < best_l
        best_l, best_p = torch.where(upd, l, best_l), torch.where(upd[:, None], P.detach(), best_p)
        hist.append(float(best_l.mean()))
        print('oracle step', k, 'mean l', float(l.mean()), 'best', hist[-1], f'{time.time() - t0:.0f}s', flush=True)
        if k == a.iters or time.time() - t0 > a.budget_s:
            break
        P.grad = g
        opt.step()
    save(dict(open=l0.cpu(), best=best_l.cpu(), P=best_p.cpu(), hist=hist, lr=a.lr, steps=k, names=sol.names), f'{tag}_oracle.pt')


def run_check(a, sol, mctx, tag):
    """Rollout parity vs sens_b.Problem; per-sample reverse-mode gradients vs forward-mode (jvp) G_i^T e_i; MMD 1/M scaling vs a full-batch autograd gradient; timing and memory."""
    sens_b.set_tf32(False)
    x0, y, ref = load_split(sol.model, 'calib', a.lim)
    xd, yd = x0.to(DEV), None if y is None else y.to(DEV)
    res = {}
    with torch.no_grad():
        mine = sol.rollout(xd, yd, Offsets(a=torch.zeros(sol.nb, device=DEV)), False)[0]
        res['rollout_maxdiff'] = float((mine - sol.prob.rollout(sol.prob.p0(), xd, yd)).abs().max())
    l, g, _, _ = per_sample(sol, (x0, y, ref), torch.zeros(len(x0), sol.nb, device=DEV), a.chunk, 'mse')
    e = (mine.reshape(len(x0), -1) - ref.to(DEV))
    gj = []
    for k in range(sol.nb):
        tg = torch.zeros(sol.prob.P, device=DEV)
        tg[sol.n - 1 + k] = 1.0
        _, col = sol.prob.jvp(xd, yd, tg)
        gj.append((2.0 / e.shape[1]) * (col.reshape(len(x0), -1) * e).sum(1))
    gj = torch.stack(gj, 1)
    res['grad_rev_vs_jvp_rel'] = float((g - gj).norm() / gj.norm())
    res['grad_rev_vs_jvp_rel_max_sample'] = float(((g - gj).norm(dim=1) / gj.norm(dim=1)).max())
    if a.obj == 'mmd':
        _, gm, _, mval = per_sample(sol, (x0, y, ref), torch.zeros(len(x0), sol.nb, device=DEV), a.chunk, 'mmd', mctx)
        c = torch.zeros(sol.nb, device=DEV, requires_grad=True)
        z, _ = sol.rollout(xd, yd, Offsets(a=c), True)
        full = torch.autograd.grad(dist_common.mmd2(dist_common.feats_grad(mctx.vae, mctx.dino, z), mctx.bank), c)[0]
        res['mmd_mean_g_vs_full_rel'] = float((gm.mean(0) - full).norm() / full.norm())
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    per_sample(sol, (x0, y, ref), torch.zeros(len(x0), sol.nb, device=DEV), a.chunk, 'mse')
    torch.cuda.synchronize()
    res['rev_s_per_sample_step'] = (time.time() - t0) / (len(x0) * sol.n)
    res['peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
    t0 = time.time()
    sample(sol, x0, y, Offsets(a=torch.zeros(sol.nb, device=DEV)), a.chunk)
    torch.cuda.synchronize()
    res['fwd_s_per_sample_step'] = (time.time() - t0) / (len(x0) * sol.n)
    print('CHECK', tag, json.dumps(res), flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(RUNS / f'{tag}_check.json', 'w'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--ctl', required=True)
    p.add_argument('--obj', default='mse')
    p.add_argument('--at', default='trained')
    p.add_argument('--arm', default='closed')
    p.add_argument('--lim', type=int, default=1000)
    p.add_argument('--chunk', type=int, default=32)
    p.add_argument('--mb', type=int, default=32)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--iters', type=int, default=100)
    p.add_argument('--eval-every', type=int, default=10)
    p.add_argument('--budget-s', type=float, default=1500)
    p.add_argument('--max-evals', type=int, default=30)
    p.add_argument('--tag-suffix', default='')
    a = p.parse_args()
    sens_b.set_tf32(False)
    torch.manual_seed(0)
    if a.model == 'sit':
        assert sit_common.GUIDANCE == 'g1375c4'
    net = sens_b.load_model(a.model)
    sol = Solver(a.model, net, a.ctl)
    mctx = MMDCtx() if a.obj == 'mmd' else None
    tag = f'{a.model}_{a.ctl}{a.tag_suffix}'
    with sdpa_kernel(SDPBackend.MATH):
        dict(check=run_check, grads=run_grads, opt=run_opt, cl=run_cl, oracle=run_oracle)[a.mode](a, sol, mctx, tag)


if __name__ == '__main__':
    main()
