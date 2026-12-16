"""Init-equivalence + finite-gradient checks for C3 (RBF cost with a FIFO generated-feature bank) and C5 (per-step CFG weight as a control), EDM2-S guid-fid, N4/N6."""
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm2_img512/scripts')
import design_edm2 as de  # noqa: E402
import edm2_common as ec  # noqa: E402
import oc_edm2 as oc  # noqa: E402
import tv_terms as tv  # noqa: E402

SEARCH = Path(__file__).resolve().parents[1]
OUT = SEARCH / 'check_tmp'


def finite(x):
    return bool(torch.isfinite(torch.as_tensor(x, dtype=torch.float64)).all())


def main():
    ctx = oc.load_ctx('cuda')
    shutil.rmtree(OUT, ignore_errors=True)
    res = {}
    val = de.load_split(ctx, str(oc.REFS), 'val')
    for n in (4, 6):
        sig = torch.tensor(oc.rho_sigmas(n), dtype=torch.float32, device='cuda')
        C = torch.zeros(n, n, device='cuda')
        wv = torch.full((n,), float(ctx['w']), device='cuda')
        with torch.no_grad():
            a = oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], val[0][:16], val[1][:16], sig, C)
            b = oc.rollout(ctx['net'], ctx['gnet'], wv, val[0][:16], val[1][:16], sig, C)
            seeds = list(range(9000000, 9000008))
            ea, _ = ec.sample(oc.ctl_hook, ctx['net'], ctx['gnet'], seeds, ctx['w'], control=(sig, C, None))
            eb, _ = ec.sample(oc.ctl_hook, ctx['net'], ctx['gnet'], seeds, wv, control=(sig, C, None))
        res[f'c5_init_equiv_N{n}'] = dict(rollout_maxabs=float((a - b).abs().max()), eval_path_maxabs=float((ea - eb).abs().max()))
    wc = torch.full((4,), float(ctx['w']), device='cuda', requires_grad=True)
    sig = torch.tensor(oc.rho_sigmas(4), dtype=torch.float32, device='cuda')
    bank = torch.load(f'{oc.REFS}/bank.pt')['feats'].cuda()
    z = oc.rollout(ctx['net'], ctx['gnet'], wc, val[0][:4], val[1][:4], sig, torch.zeros(4, 4, device='cuda'), grad=True)
    g = torch.autograd.grad(oc.mmd2(ctx['feat'](z, grad=True), bank), wc)[0]
    res['c5_grad_cfg'] = dict(grad=g.tolist(), finite=finite(g), nonzero=bool((g != 0).any()))
    st = tv.tv_state('mmd_rbf', bank, None)
    f = torch.nn.functional.normalize(torch.randn(32, bank.shape[1], device='cuda'), dim=-1).requires_grad_(True)
    ga = torch.autograd.grad(tv.tv_loss('mmd_rbf', f, None, st), f)[0]
    gb = torch.autograd.grad(tv.rbf_bank_loss(f, st, []), f)[0]
    mem = [torch.nn.functional.normalize(torch.randn(32, bank.shape[1], device='cuda'), dim=-1) for _ in range(20)] + [f.detach()[:1].clone()]
    gm = torch.autograd.grad(tv.rbf_bank_loss(f, st, mem), f)[0]
    res['c3_empty_bank_vs_unbiased'] = dict(grad_rel_maxdiff=float((ga - gb).abs().max() / ga.abs().max()),
                                           value_diff=float(tv.tv_loss('mmd_rbf', f, None, st) - tv.rbf_bank_loss(f, st, [])), bank_grad_finite=finite(gm))
    base = dict(n=4, mb=8, test_split='val', out_dir=str(OUT), variants=True, val_every_s=1e9)
    r3 = de.main(de.Args(name='chk_c3', objective='mmd_rbf', gen_bank=20, max_iters=3, snr_batches=3, **base), ctx=ctx)
    res['c3_design'] = dict(val_init=r3['val_init'], val_best=r3['val_best'], grad_snr=r3['grad_snr'], grad_snr_unbiased=r3['grad_snr_unbiased'], gen_bank_size=r3['gen_bank_size'],
                            finite=finite(r3['sigmas']) and finite(r3['C']) and finite(r3['grad_snr']))
    r5 = de.main(de.Args(name='chk_c5', objective='mmd', cfg_ctl=True, max_iters=2, **base), ctx=ctx)
    v5 = {t: json.load(open(OUT / f'chk_c5_{t}.json'))['cfg_w'] for t in ('final', 'ema')}
    res['c5_design'] = dict(val_init=r5['val_init'], val_best=r5['val_best'], cfg_w_best=r5['cfg_w'], cfg_w_final=v5['final'], cfg_w_ema=v5['ema'],
                            finite=finite(v5['final']) and finite(r5['sigmas']) and finite(r5['C']), cfg_changed=any(abs(x - float(ctx['w'])) > 0 for x in v5['final']))
    ok = all(v['rollout_maxabs'] == 0 and v['eval_path_maxabs'] == 0 for k, v in res.items() if k.startswith('c5_init')) and res['c5_grad_cfg']['finite'] and res['c5_grad_cfg']['nonzero'] \
        and res['c3_empty_bank_vs_unbiased']['grad_rel_maxdiff'] < 1e-4 and res['c3_empty_bank_vs_unbiased']['bank_grad_finite'] and res['c3_design']['finite'] and res['c5_design']['finite'] and res['c5_design']['cfg_changed']
    res['pass'] = bool(ok)
    json.dump(res, open(SEARCH / 'logs' / 'check_c3c5.json', 'w'), indent=1)
    print(json.dumps(res, indent=1), flush=True)
    shutil.rmtree(OUT)
    assert ok, 'check failed'


if __name__ == '__main__':
    main()
