"""Init-equivalence and finite-gradient checks for the S-section variants (V2 free start+end, V3 xi, V4a patch, V4b multi-layer, V5 fd) on EDM2-S guid-fid, N4."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import scipy.linalg
import torch

sys.path.insert(0, '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm2_img512/scripts')
import design_edm2 as de  # noqa: E402
import oc_edm2 as oc  # noqa: E402
import spaces as sp  # noqa: E402
import tv_terms as tv  # noqa: E402

DEV = 'cuda'
N = 4
OUT = Path(__file__).resolve().parents[1] / 'check_tmp'


def finite(name, params):
    ok = all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in params)
    print(f'GRAD {name} finite_nonzero={ok} norms={[round(float(p.grad.norm()), 6) for p in params]}', flush=True)
    return ok


def rollout_loss(ctx, split, sig, C, xi, loss_fn, n=8):
    z = oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], split[0][:n], split[1][:n], sig, C, xi, grad=True)
    return loss_fn(z)


def main():
    ctx = oc.load_ctx(DEV)
    val = de.load_split(ctx, oc.REFS, 'val')
    bank = torch.load(f'{oc.REFS}/bank.pt')['feats'].to(DEV)
    w0, C0, _ = oc.init_params('ddim', N)
    w = torch.tensor(w0, dtype=torch.float32, device=DEV).requires_grad_(True)
    C = torch.tensor(C0, dtype=torch.float32, device=DEV).requires_grad_(True)
    M = oc.mask(N)
    l0 = torch.tensor(oc.LOG_MAX, dtype=torch.float32, device=DEV).requires_grad_(True)
    ln = torch.tensor(oc.LOG_MIN, dtype=torch.float32, device=DEV).requires_grad_(True)
    res = {}
    # V2 init equivalence
    sig_ref = oc.sigmas_from_w(w.detach())
    sig_v2 = de.sigmas_of(w.detach(), 'softmax', ln.detach(), l0.detach())
    res['v2_sigma_maxabs_diff'] = float((sig_ref - sig_v2).abs().max())
    res['v2_sigma_bitwise'] = bool(torch.equal(sig_ref, sig_v2))
    with torch.no_grad():
        z_ref = oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], val[0][:8], val[1][:8], sig_ref, C0t := torch.zeros(N, N, device=DEV))
        z_v2 = oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], val[0][:8], val[1][:8], sig_v2, C0t)
    res['v2_rollout_maxabs_diff'] = float((z_ref - z_v2).abs().max())
    res['v2_rollout_bitwise'] = bool(torch.equal(z_ref, z_v2))
    res['v2_rollout_absmax'] = float(z_ref.abs().max())
    sig = de.sigmas_of(w, 'softmax', ln, l0)
    rollout_loss(ctx, val, sig, C * M, None, lambda z: oc.mmd2(ctx['feat'](z, grad=True, chunk=2), bank)).backward()
    res['v2_grad_ok'] = finite('V2 l0,ln,w,C', [l0, ln, w, C])
    # V3 xi
    xi = torch.zeros(N, device=DEV, requires_grad=True)
    with torch.no_grad():
        z_xi = oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], val[0][:8], val[1][:8], sig_ref, C0t, xi.detach())
    res['v3_xi0_rollout_maxabs_diff'] = float((z_ref - z_xi).abs().max())
    res['v3_xi0_bitwise'] = bool(torch.equal(z_ref, z_xi))
    for p in (w, C, xi):
        p.grad = None
    rollout_loss(ctx, val, oc.sigmas_from_w(w), C * M, xi, lambda z: oc.mmd2(ctx['feat'](z, grad=True, chunk=2), bank)).backward()
    res['v3_grad_ok'] = finite('V3 xi,w,C', [xi, w, C])
    # V4a patch
    zt = val[2][:16]
    cls_f, pat_f = ctx['feat'](zt), ctx['feat'](zt, patch=True)
    res['v4a_cls_half_maxabs_diff'] = float((pat_f[:, :768] - cls_f).abs().max())
    res['v4a_patch_shape'] = list(pat_f.shape)
    pb = de.patch_bank(ctx, oc.REFS)
    res['v4a_bank_patch_shape'] = list(pb.shape)
    res['v4a_bank_cls_half_vs_bank_maxabs_diff'] = float((pb[:, :768] - bank).abs().max())
    tvs = tv.tv_state('mmd_patch', pb, None)
    for p in (w, C):
        p.grad = None
    rollout_loss(ctx, val, oc.sigmas_from_w(w), C * M, None, lambda z: tv.tv_loss('mmd_patch', ctx['feat'](z, grad=True, chunk=2, patch=True), None, tvs)).backward()
    res['v4a_grad_ok'] = finite('V4a w,C', [w, C])
    res['v4a_val_ref_mmd_vs_bank'] = float(oc.mmd2(pat_f, pb))
    # V4b multi-layer
    sf = sp.SpaceFeat(ctx, 'dinoml', str(oc.REFS))
    mlf = sf(zt)
    res['v4b_bank_shape'] = list(sf.bank.shape)
    res['v4b_feat_sqnorm'] = float(mlf.pow(2).sum(1).mean())
    res['v4b_last_cls_vs_headline_maxabs_diff'] = float((mlf[:, -768:] - cls_f).abs().max())
    res['v4b_val_ref_mmd_vs_bank'] = float(oc.mmd2(mlf.double(), sf.bank.double()))
    res['v4b_headline_val_ref_mmd_vs_bank'] = float(oc.mmd2(cls_f, bank))
    for p in (w, C):
        p.grad = None
    rollout_loss(ctx, val, oc.sigmas_from_w(w), C * M, None, lambda z: oc.mmd2(sf(z, grad=True, chunk=2).double(), sf.bank.double()).float()).backward()
    res['v4b_grad_ok'] = finite('V4b w,C', [w, C])
    # V5 fd
    fst = tv.tv_state('fd', bank, None)
    b = bank.double().cpu().numpy()
    x = ctx['feat'](val[2][:256]).double().cpu().numpy()
    s_b, s_x = np.cov(b.T), np.cov(x.T)
    root = scipy.linalg.sqrtm(s_b @ s_x).real
    fd_ref = float(((x.mean(0) - b.mean(0)) ** 2).sum() + np.trace(s_x) + np.trace(s_b) - 2 * np.trace(root))
    fd_mine = float(tv.fd_loss(torch.tensor(x, device=DEV), fst))
    res['v5_fd_scipy'], res['v5_fd_ours'], res['v5_fd_rel_diff'] = fd_ref, fd_mine, abs(fd_ref - fd_mine) / abs(fd_ref)
    res['v5_fd_bank_half_vs_bank'] = float(tv.fd_loss(bank[:256], fst))
    for p in (w, C):
        p.grad = None
    rollout_loss(ctx, val, oc.sigmas_from_w(w), C * M, None, lambda z: tv.tv_loss('fd', ctx['feat'](z, grad=True, chunk=2), None, fst), n=32).backward()
    res['v5_grad_ok'] = finite('V5 w,C (mb 32)', [w, C])
    # integrated main() runs, 2 iterations each, test split = val
    shutil.rmtree(OUT, ignore_errors=True)
    base = dict(n=N, max_iters=2, mb=8, test_split='val', out_dir=str(OUT), variants=True, val_every_s=1e9)
    runs = dict(v2z=dict(objective='mmd', free_start=True, free_end=True, lr_h=0.0, lr_c=0.0), v2=dict(objective='mmd', free_start=True, free_end=True), v3=dict(objective='mmd', xi=True),
                v4a=dict(objective='mmd_patch'), v4b=dict(objective='spmmd', space='dinoml'), v5=dict(objective='fd', mb=32))
    for k, kw in runs.items():
        de.main(de.Args(name=f'chk_{k}', **{**base, **kw}), ctx=ctx)
    for tag in ('final', 'ema'):
        c = json.load(open(OUT / f'chk_v2z_{tag}.json'))
        res[f'v2z_{tag}_sigmas_vs_rho_maxrel'] = float(np.max(np.abs(np.array(c['sigmas']) / oc.rho_sigmas(N) - 1)))
        res[f'v2z_{tag}_C_absmax'] = float(np.abs(np.array(c['C'])).max())
        c2 = json.load(open(OUT / f'chk_v2_{tag}.json'))
        res[f'v2_{tag}_sigma0_sigmaN'] = [c2['sigmas'][0], c2['sigmas'][-1]]
    for k in runs:
        c = json.load(open(OUT / f'chk_{k}.json'))
        res[f'main_{k}'] = dict(val_init=c['val_init'], val_best=c['val_best'], sigmas=c['sigmas'], finite=bool(np.isfinite(np.array(c['sigmas'])).all() and np.isfinite(np.array(c['C'])).all()))
    json.dump(res, open(OUT.parent / 'logs' / 'check_results.json', 'w'), indent=1)
    print(json.dumps(res, indent=1), flush=True)
    shutil.rmtree(OUT)


if __name__ == '__main__':
    main()
