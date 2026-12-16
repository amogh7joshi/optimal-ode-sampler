"""Analytic Phase B: terminal sensitivity G = d x_N / d p over the independent controls (forward-mode jvp through the whole rollout), FD + vjp validation, linearisation study, control Gram analysis.
p = [a (N-1 coords of the softmax logits w in the orthogonal complement of 1: the null direction is removed), c (free ours3 C entries), e (evaluation-time offsets xi)].
xi is an actual control only for the EDM F1 controls; elsewhere it is a hypothetical extra block evaluated at xi = 0 (SiT: t_eval = t_i + xi_i; EDM: s_eval = s_i exp(xi_i))."""
import argparse
import functools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import ls_core
import ls_edm
import ls_sit
import edm_common as ec
import oc_edm
import sit_common
from design import rollout as sit_design_rollout

DEV = 'cuda'
Z = Path('analytic')
PARTS = Z / 'b_parts'
SIT_CTL = Path(sit_common.ROOT) / 'controlled/controls'
MAG_ABS = (1e-3, 3e-3, 1e-2, 3e-2)
MAG_REL = (0.03, 0.1, 0.3, 0.6, 1.0)


def set_tf32(flag):
    torch.backends.cuda.matmul.allow_tf32 = flag
    torch.backends.cudnn.allow_tf32 = flag


def complement_basis(n):
    """Orthonormal basis (n x n-1) of the complement of the all-ones vector (the softmax null direction)."""
    q = np.linalg.qr(np.column_stack([np.ones(n), np.eye(n)[:, :n - 1]]))[0][:, 1:]
    return torch.tensor(q, dtype=torch.float32, device=DEV)


def to_dev(triple):
    return tuple(torch.tensor(v, dtype=torch.float32, device=DEV) for v in triple)


def load_controls(model, name):
    """Returns n, xi_is_control, and the (w, C, xi) float32 triples at the trained control and at its optimisation init (as recorded in the control JSON)."""
    if model == 'sit':
        ctl = json.load(open(SIT_CTL / f'{name}.json'))
        n = ctl['n']
        assert ctl['init'] == 'euler'
        trained = (np.log(ctl['dt']), np.array(ctl['C']), np.zeros(n))
        init = (np.zeros(n), np.zeros((n, n)), np.zeros(n))
    else:
        ctl = json.load(open(oc_edm.CONTROLS / f'{name}.json'))
        n = ctl['n']
        xi = np.array(ctl['xi']) if ctl.get('xi') is not None else np.zeros(n)
        trained = (np.log(ctl['dt']), np.array(ctl['C']), xi)
        w0, c0 = oc_edm.init_params(ctl['init'], n)
        init = (w0, c0, oc_edm.init_xi(ctl['init'], n))
    return n, ctl.get('xi') is not None, dict(trained=to_dev(trained), init=to_dev(init)), ctl


class Problem:
    """x_N(p) around a base control (w0, C0, xi0); blocks T (timesteps), B (blending), E (evaluation time)."""

    def __init__(self, model, net, n, base):
        self.model, self.net, self.n = model, net, n
        self.w0, self.C0, self.xi0 = base
        self.Q = complement_basis(n)
        m = oc_edm.mask('ours3', n, device='cpu').numpy()
        self.idx = [(i, j) for i in range(n) for j in range(n) if m[i, j] > 0]
        S = np.zeros((n * n, len(self.idx)))
        for k, (i, j) in enumerate(self.idx):
            S[i * n + j, k] = 1.0
        self.S = torch.tensor(S, dtype=torch.float32, device=DEV)
        nt, nb = n - 1, len(self.idx)
        self.blocks = dict(T=list(range(nt)), B=list(range(nt, nt + nb)), E=list(range(nt + nb, nt + nb + n)))
        self.blocks['B_lag1'] = [nt + k for k, (i, j) in enumerate(self.idx) if i - j == 1]
        self.blocks['B_lag2'] = [nt + k for k, (i, j) in enumerate(self.idx) if i - j == 2]
        self.names = [f'a{k}' for k in range(nt)] + [f'C{i},{j}' for i, j in self.idx] + [f'xi{k}' for k in range(n)]
        self.P = nt + nb + n

    def unpack(self, p):
        nt, nb = self.n - 1, len(self.idx)
        w = self.w0 + self.Q @ p[:nt]
        C = self.C0 + (self.S @ p[nt:nt + nb]).view(self.n, self.n)
        return w, C, self.xi0 + p[nt + nb:]

    def coords_of(self, other):
        """Reduced coordinates of another control relative to the base (the w difference projected off the null direction)."""
        w, C, xi = other
        return torch.cat([self.Q.T @ (w - self.w0), torch.stack([C[i, j] - self.C0[i, j] for i, j in self.idx]), xi - self.xi0])

    def rollout(self, p, x0, y):
        w, C, xi = self.unpack(p)
        if self.model == 'edm':
            return oc_edm.rollout(self.net, x0, oc_edm.sigmas_from_w(w), C, xi=xi)
        dt = torch.softmax(w, 0)
        t = torch.cat([torch.zeros(1, device=DEV), torch.cumsum(dt, 0)[:-1]])
        x, vs = x0, []
        for i in range(self.n):
            vs.append(sit_common.velocity(self.net, x, t[i] + xi[i], y))
            wts = torch.cat([C[i, :i], (1.0 - C[i, :i].sum()).view(1)])
            x = x + dt[i] * sum(wts[j] * vs[j] for j in range(i + 1))
        return x

    def p0(self):
        return torch.zeros(self.P, device=DEV)

    def jvp(self, x0, y, tangent, p=None):
        fn = functools.partial(self.rollout, x0=x0, y=y)
        with torch.no_grad():
            return torch.func.jvp(fn, (self.p0() if p is None else p,), (tangent,))

    def sensitivity(self, x0, y, batch):
        """G [M, D, P] (cpu float32) and x_N [M, D]: one jvp per control direction per batch."""
        gs, xs = [], []
        for b in range(0, len(x0), batch):
            xb, yb = x0[b:b + batch].to(DEV), (None if y is None else y[b:b + batch].to(DEV))
            cols = []
            for k in range(self.P):
                xN, col = self.jvp(xb, yb, torch.eye(self.P, device=DEV)[k])
                cols.append(col.reshape(len(xb), -1).cpu())
            gs.append(torch.stack(cols, -1))
            xs.append(xN.reshape(len(xb), -1).cpu())
        return torch.cat(gs), torch.cat(xs)


def load_model(model):
    if model == 'sit':
        assert sit_common.GUIDANCE == 'g1375c4', sit_common.GUIDANCE
        net = sit_common.load_model()
    else:
        net = ec.load_net()
        ls_edm.patch_attention(net)
        for q in net.parameters():
            q.requires_grad_(False)
    return net


def load_split(model, split, lim):
    if model == 'sit':
        d = torch.load(f'{sit_common.ROOT}/controlled/refs_calib_g1375c4.pt')['calib'] if split == 'calib' else torch.load(f'{sit_common.ROOT}/refs_test_g1375c4.pt')['test']
        return d['noise'][:lim], d['y'][:lim], d['ref'][:lim].reshape(min(lim, len(d['ref'])), -1)
    d = torch.load(oc_edm.REFS / f'{split}.pt')
    return d['noise'][:lim], None, d['ref'][:lim].reshape(min(lim, len(d['ref'])), -1)


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp(min=1e-30))


def validate(prob, x0, y, eps_list):
    """fp32 (TF32 off): jvp G vs central FD per column and vs reverse mode (vjp of a random projection); also the TF32-on jvp error and the rollout identity vs the production code."""
    set_tf32(False)
    G, xN = prob.sensitivity(x0, y, len(x0))
    out = dict(P=prob.P, batch=len(x0), names=prob.names)
    for eps in eps_list:
        fd = []
        with torch.no_grad():
            for k in range(prob.P):
                e = torch.eye(prob.P, device=DEV)[k] * eps
                fd.append(((prob.rollout(e, x0, y) - prob.rollout(-e, x0, y)) / (2 * eps)).reshape(len(x0), -1).cpu())
        fd = torch.stack(fd, -1)
        percol = [rel(fd[..., k], G[..., k]) for k in range(prob.P)]
        out[f'fd_{eps:g}'] = dict(rel_all=rel(fd, G), rel_col_max=max(percol), rel_col_median=float(np.median(percol)), rel_col=percol)
    p = prob.p0().requires_grad_(True)
    R = torch.randn(len(x0), G.shape[1], generator=torch.Generator().manual_seed(0))
    xr = prob.rollout(p, x0, y).reshape(len(x0), -1)
    grad = torch.autograd.grad((xr * R.to(DEV)).sum(), p)[0].cpu()
    out['vjp_rel'] = rel(torch.einsum('mdp,md->p', G, R), grad)
    set_tf32(True)
    G32, _ = prob.sensitivity(x0, y, len(x0))
    out['jvp_tf32_vs_fp32_rel'] = rel(G32, G)
    set_tf32(False)
    return out


def timing(prob, x0, y, flag):
    set_tf32(flag)
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        prob.rollout(prob.p0(), x0, y)
    torch.cuda.synchronize()
    t1 = time.time()
    prob.jvp(x0, y, torch.eye(prob.P, device=DEV)[0])
    torch.cuda.synchronize()
    t2 = time.time()
    return dict(tf32=flag, batch=len(x0), rollout_s=t1 - t0, jvp_s=t2 - t1, jvp_per_sample_step_s=(t2 - t1) / (len(x0) * prob.n))


def linearisation(prob, other, x0, y, seed=0):
    """At the base control: x_N(p0 + m d) - x_N(p0) vs m G d (fp32, TF32 off) for random unit directions per block and the unit direction toward the other control."""
    set_tf32(False)
    g = torch.Generator().manual_seed(seed)
    dirs = {}
    for blk in ('T', 'B', 'E'):
        d = torch.zeros(prob.P)
        d[prob.blocks[blk]] = torch.randn(len(prob.blocks[blk]), generator=g)
        dirs[f'rand_{blk}'] = d / d.norm()
    po = prob.coords_of(other).cpu()
    dist = float(po.norm())
    dirs['toward_other'] = po / dist
    dist_actual = float(po[prob.blocks['T'] + prob.blocks['B']].norm())
    mags = sorted(set(MAG_ABS) | {m * dist for m in MAG_REL})
    with torch.no_grad():
        base = prob.rollout(prob.p0(), x0, y)
    out = dict(dist=dist, dist_actual_TB=dist_actual, mags=mags, dirs={})
    for name, d in dirs.items():
        d = d.to(DEV)
        _, gd = prob.jvp(x0, y, d)
        errs, dnorm = [], []
        with torch.no_grad():
            for m in mags:
                dx = prob.rollout(m * d, x0, y) - base
                errs.append(rel(m * gd, dx))
                dnorm.append(float(dx.norm() / base.norm()))
        out['dirs'][name] = dict(rel_err=errs, dx_rel=dnorm)
    return out


def stack(G, r):
    return G.to(DEV, torch.float64).reshape(-1, G.shape[-1]), r.to(DEV, torch.float64).reshape(-1)


def gram(prob, Gc, ec_, Gt, et, xi_is_control):
    """Control Gram W = (1/M) sum_i G_i^T G_i on calib, its correlation form and spectra, block principal angles, residual alignment (calib fit, held-out apply), per-sample alignment."""
    M = Gc.shape[0]
    Gs, rs = stack(Gc, -ec_)
    Gts, rts = stack(Gt, -et)
    W = Gs.T @ Gs / M
    d = W.diag()
    corr = W / torch.sqrt(d[:, None] * d[None, :])
    bl = prob.blocks
    sets = dict(T=bl['T'], B=bl['B'], E=bl['E'], TB=bl['T'] + bl['B'], TE=bl['T'] + bl['E'], TBE=bl['T'] + bl['B'] + bl['E'], T_Blag1=bl['T'] + bl['B_lag1'])
    actual = 'TBE' if xi_is_control else 'TB'
    res = dict(M=M, D=Gc.shape[1], names=prob.names, blocks=bl, actual_set=actual, xi_is_control=xi_is_control, W=W.tolist(), diag=d.tolist(), corr=corr.tolist(), spectra={}, angles={}, align={})
    for s in ('TB', 'TBE', 'T', 'B'):
        ix = sets[s]
        ew = torch.linalg.eigvalsh(W[ix][:, ix]).flip(0)
        ecr, vcr = torch.linalg.eigh(corr[ix][:, ix])
        ecr, vcr = ecr.flip(0), vcr.flip(1)
        near = []
        for k in (1, 2):
            v = vcr[:, -k]
            top = torch.argsort(v.abs(), descending=True)[:4]
            near.append(dict(eig=float(ecr[-k]), loadings={prob.names[ix[t]]: float(v[t]) for t in top}))
        res['spectra'][s] = dict(eig_W=ew.tolist(), eig_corr=ecr.tolist(), pr_W=float(ew.sum() ** 2 / ew.pow(2).sum()), pr_corr=float(ecr.sum() ** 2 / ecr.pow(2).sum()),
                                 cond_W=float(ew[0] / ew[-1].clamp(min=1e-300)), cond_corr=float(ecr[0] / ecr[-1].clamp(min=1e-300)), near_null=near)
    pairs = dict(T_vs_B=('T', 'B'), TB_vs_E=('TB', 'E'), E_vs_T=('E', 'T'), E_vs_B=('E', 'B'), Blag2_vs_T_Blag1=('B_lag2', 'T_Blag1'), Blag1_vs_T=('B_lag1', 'T'))
    for k, (a, b) in pairs.items():
        ia, ib = sets.get(a, bl.get(a)), sets.get(b, bl.get(b))
        if ia and ib:
            res['angles'][k] = ls_core.principal_angles(Gs[:, ia], Gs[:, ib])
    for s in ('T', 'B', 'E', 'TB', 'TE', 'TBE'):
        ix = sets[s]
        fit, u = ls_core.ls_fit(Gs[:, ix], rs)
        fit['test'] = ls_core.apply_u(Gts[:, ix], rts, u)
        fit['test_oracle_eta'] = ls_core.ls_fit(Gts[:, ix], rts)[0]['eta']
        Gb = Gc[:, :, ix].to(DEV, torch.float64)
        q = torch.linalg.qr(Gb)[0]
        e64 = ec_.to(DEV, torch.float64)
        ps = (torch.einsum('mdp,md->mp', q, e64).pow(2).sum(1) / e64.pow(2).sum(1)).cpu()
        fit['per_sample_eta_mean'], fit['per_sample_eta_median'] = float(ps.mean()), float(ps.median())
        fit['grad_rel'] = float((Gs[:, ix].T @ rs).norm() / (Gs[:, ix].norm() * rs.norm()))
        res['align'][s] = fit
        del Gb, q
    res['mse_calib'], res['mse_test'] = float(ec_.pow(2).mean()), float(et.pow(2).mean())
    return res


def run_validate(a):
    out = {}
    for model, name, nb in (('edm', 's_mse_N4', 8), ('edm', 'f1_mse_N4', 8), ('sit', 'g1375c4_s_mse_N3', 4)):
        if model not in a.models:
            continue
        net = load_model(model)
        n, xic, ctls, ctl = load_controls(model, name)
        prob = Problem(model, net, n, ctls['trained'])
        x0, y, _ = load_split(model, 'calib', nb)
        x0, y = x0.to(DEV), (None if y is None else y.to(DEV))
        set_tf32(False)
        with torch.no_grad():
            mine = prob.rollout(prob.p0(), x0, y)
            if model == 'sit':
                prod = sit_design_rollout(net, x0, y, ctls['trained'][0], ctls['trained'][1], False)
            else:
                p, sig, C = oc_edm.load_control(name)
                prod = oc_edm.rollout(net, x0, sig, C, xi=None if ctl.get('xi') is None else torch.tensor(ctl['xi'], device=DEV))
        r = dict(rollout_maxdiff_vs_production=float((mine - prod).abs().max()), checks=validate(prob, x0, y, (1e-2, 1e-3, 1e-4)))
        xt, yt, _ = load_split(model, 'calib', 32)
        xt, yt = xt.to(DEV), (None if yt is None else yt.to(DEV))
        r['timing'] = [timing(prob, xt, yt, f) for f in (False, True, False, True)][2:]
        out[f'{model}_{name}'] = r
        print(model, name, json.dumps(ls_core.numpy_safe({k: v for k, v in r.items() if k != 'checks'})), {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'rel_col'}) for k, v in r['checks'].items() if k != 'names'}, flush=True)
        del net
        torch.cuda.empty_cache()
    json.dump(ls_core.numpy_safe(out), open(Z / 'results_b_validate.json', 'w'), indent=1)


def run_gram(a):
    PARTS.mkdir(exist_ok=True)
    net = load_model(a.models)
    calib, test = load_split(a.models, 'calib', a.m), load_split(a.models, 'test', a.m_test)
    for name in a.ctls.split(','):
        n, xic, ctls, ctl = load_controls(a.models, name)
        for cond in a.conds.split(','):
            t0 = time.time()
            prob = Problem(a.models, net, n, ctls[cond])
            other = ctls['init' if cond == 'trained' else 'trained']
            xl, yl, _ = calib
            lin = linearisation(prob, other, xl[:a.m_lin].to(DEV), None if yl is None else yl[:a.m_lin].to(DEV))
            t1 = time.time()
            set_tf32(bool(a.tf32))
            Gc, xc = prob.sensitivity(calib[0], calib[1], a.batch)
            Gt, xt = prob.sensitivity(test[0], test[1], a.batch)
            t2 = time.time()
            res = gram(prob, Gc, xc - calib[2], Gt, xt - test[2], xic)
            res.update(model=a.models, ctl=name, n=n, cond=cond, tf32_G=bool(a.tf32), lin=lin, m_lin=a.m_lin, lin_s=t1 - t0, G_s=t2 - t1, analysis_s=time.time() - t2,
                       nfe_G=(len(calib[0]) + len(test[0])) * n * prob.P, jvps=(len(calib[0]) + len(test[0])) * prob.P)
            json.dump(ls_core.numpy_safe(res), open(PARTS / f'{a.models}_{name}_{cond}.json', 'w'))
            al = res['align']
            print(name, cond, f"lin {t1 - t0:.0f}s G {t2 - t1:.0f}s", 'eta TB/TBE calib', round(al['TB']['eta'], 4), round(al['TBE']['eta'], 4), 'test', round(al['TB']['test']['eta'], 4),
                  'pr_corr', round(res['spectra']['TB']['pr_corr'], 2), 'T_vs_B', [round(v, 1) for v in res['angles']['T_vs_B']], flush=True)
            del Gc, Gt
            torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', default='gram')
    p.add_argument('--models', default='edm,sit')
    p.add_argument('--ctls', default='')
    p.add_argument('--conds', default='trained,init')
    p.add_argument('--m', type=int, default=256)
    p.add_argument('--m-test', type=int, default=256)
    p.add_argument('--m-lin', type=int, default=16)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--tf32', type=int, default=0)
    a = p.parse_args()
    with sdpa_kernel(SDPBackend.MATH):
        run_validate(a) if a.mode == 'validate' else run_gram(a)


if __name__ == '__main__':
    main()
