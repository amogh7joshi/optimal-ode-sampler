"""Model-agnostic float64 linear algebra for the final-step analysis: stacked system B u = r, QR least squares, spectra, held-out eta, principal angles, L-BFGS check."""
import time

import numpy as np
import torch

RANK_RTOL = 1e-6


def flat(cols):
    return torch.stack([c.reshape(-1) for c in cols], 1)


def ls_fit(B, r):
    """Least squares via thin QR of the stacked matrix (never the normal matrix); the k x k triangular solve uses gelsd so rank deficiency is handled."""
    t0 = time.time()
    Q, R = torch.linalg.qr(B)
    qtr = Q.T @ r
    u = torch.linalg.lstsq(R.cpu(), qtr.cpu().unsqueeze(1), driver='gelsd').solution.squeeze(1).to(B.device)
    sv = torch.linalg.svdvals(R)
    norms = B.norm(dim=0)
    sv_cn = torch.linalg.svdvals(R / norms[None, :])
    resid = r - B @ u
    rr = float(r.pow(2).sum())
    out = dict(u=u.tolist(), eta=1.0 - float(resid.pow(2).sum()) / rr, eta_qr=float(qtr.pow(2).sum()) / rr, sv=sv.tolist(),
               rank=int((sv > RANK_RTOL * sv[0]).sum()), rank_rtol=RANK_RTOL, cond=float(sv[0] / sv[-1]), cond_colnorm=float(sv_cn[0] / sv_cn[-1]),
               col_norms=norms.tolist(), mse_before=rr / r.numel(), mse_after=float(resid.pow(2).mean()), solve_s=time.time() - t0)
    return out, u


def apply_u(B, r, u):
    resid = r - B @ u
    rr = float(r.pow(2).sum())
    return dict(eta=1.0 - float(resid.pow(2).sum()) / rr, mse_before=rr / r.numel(), mse_after=float(resid.pow(2).mean()))


def principal_angles(A, B):
    """Degrees between span(A) and span(B) (columns), smallest first."""
    Qa, Qb = torch.linalg.qr(A)[0], torch.linalg.qr(B)[0]
    cos = torch.linalg.svdvals(Qa.T @ Qb).clamp(max=1.0)
    return torch.rad2deg(torch.arccos(cos)).tolist()


def lbfgs_check(B, r, u_star):
    """Autograd solution of the same subproblem (L-BFGS, float64) vs the QR solution: relative coefficient difference and relative objective gap."""
    u = torch.zeros(B.shape[1], dtype=torch.float64, device=B.device, requires_grad=True)
    scale = float(r.pow(2).sum())
    opt = torch.optim.LBFGS([u], lr=1.0, max_iter=2000, tolerance_grad=1e-15, tolerance_change=1e-18, history_size=50, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = (B @ u - r).pow(2).sum() / scale
        loss.backward()
        return loss

    for _ in range(5):
        opt.step(closure)
    ud = u.detach()
    f = lambda v: float((B @ v - r).pow(2).sum()) / scale
    return dict(u_lbfgs=ud.tolist(), rel_coef_diff=float((ud - u_star).norm() / u_star.norm().clamp(min=1e-300)), obj_ls=f(u_star), obj_lbfgs=f(ud),
                rel_obj_gap=(f(ud) - f(u_star)) / max(f(u_star), 1e-300))


def families(n):
    """Final-step history column sets (indices j of b_j, j < n-1)."""
    fam = {'2v': [n - 2], '3v': [n - 2, n - 3], 'full': list(range(n - 1))}
    return {k: sorted(v) for k, v in fam.items()}


def analyse(cal, tst, n, trained_u=None, lbfgs=True):
    """cal/tst: dict(r=[M] float64, hist={j: [M]}, tcol=[M]); returns all Task 1/2 numbers for one (model, N, conditioning)."""
    res = dict(families={}, angles={})
    fams = families(n)
    for name, idx in fams.items():
        for with_t in (False, True):
            key = name + ('+t' if with_t else '')
            Bc = flat([cal['hist'][j] for j in idx] + ([cal['tcol']] if with_t else []))
            Bt = flat([tst['hist'][j] for j in idx] + ([tst['tcol']] if with_t else []))
            fit, u = ls_fit(Bc, cal['r'])
            fit['cols'] = [f'b{j}' for j in idx] + (['t'] if with_t else [])
            fit['local'] = with_t
            fit['test'] = apply_u(Bt, tst['r'], u)
            fit['test_oracle_eta'] = ls_fit(Bt, tst['r'])[0]['eta']
            if lbfgs and (key in ('3v', 'full+t')):
                fit['lbfgs'] = lbfgs_check(Bc, cal['r'], u)
            res['families'][key] = fit
            del Bc, Bt
    if trained_u is not None:
        tu = torch.tensor([trained_u[j] for j in fams['3v']], dtype=torch.float64, device=cal['r'].device)
        res['trained_3v'] = dict(u=tu.tolist(), calib=apply_u(flat([cal['hist'][j] for j in fams['3v']]), cal['r'], tu),
                                 test=apply_u(flat([tst['hist'][j] for j in fams['3v']]), tst['r'], tu))
    h = cal['hist']
    res['angles']['3v_add_vs_2v'] = principal_angles(flat([h[n - 3]]), flat([h[n - 2]]))
    if n >= 4:
        res['angles']['full_add_vs_3v'] = principal_angles(flat([h[j] for j in range(n - 3)]), flat([h[n - 2], h[n - 3]]))
    for name, idx in fams.items():
        res['angles'][f't_vs_{name}'] = principal_angles(flat([cal['tcol']]), flat([h[j] for j in idx]))
    res['angles']['r_vs_t'] = principal_angles(flat([cal['r']]), flat([cal['tcol']]))
    return res


def build_system(xprev, evals, tcol, ref, h_scale):
    """Float64 system on the device of xprev: r = ref - (x_{N-1} + c v_{N-1}) is formed by the caller via base; here columns c (e_j - e_{N-1}) and c * tcol."""
    last = evals[-1]
    return {j: h_scale * (evals[j] - last) for j in range(len(evals) - 1)}, h_scale * tcol


def numpy_safe(o):
    if isinstance(o, dict):
        return {k: numpy_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [numpy_safe(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o
