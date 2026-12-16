"""Finite-gradient check + 2-iteration design_edm2 smoke for the dino_rbf objective (writes only to /tmp)."""
import sys

import torch

S = 'edm2_img512/scripts'
sys.path.insert(0, S)
import design_edm2 as de  # noqa: E402
import oc_edm2 as oc  # noqa: E402
import tv_terms as tv  # noqa: E402

DEV = 'cuda'


def main():
    ctx = oc.load_ctx(DEV)
    cal = de.load_split(ctx, str(oc.REFS), 'calib')
    val = tuple(v[:64] for v in de.load_split(ctx, str(oc.REFS), 'val'))
    b = torch.load(f'{oc.REFS}/bank.pt')
    bank = b['feats'].to(DEV)
    tvs = tv.tv_state('mmd_rbf', bank, b['labels'].to(DEV))
    valf = ctx['feat'](val[2])
    w0, C0, xi0 = oc.init_params('ddim', 4)
    w = torch.tensor(w0, dtype=torch.float32, device=DEV).requires_grad_(True)
    C = torch.tensor(C0, dtype=torch.float32, device=DEV).requires_grad_(True)
    M = de.family_mask('ours3', 4)
    v0 = de.evaluate(ctx, val, bank, oc.sigmas_from_w(w.detach()), (C * M).detach(), None, 64, ['dino', 'mmd_rbf'], valf, tvs, None)
    print('init val', v0, flush=True)
    z = oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], cal[0][:8], cal[1][:8], oc.sigmas_from_w(w), C * M, None, grad=True)
    fz = ctx['feat'](z, grad=True, chunk=2)
    loss = (fz - ctx['feat'](cal[2][:8])).pow(2).sum(1).mean() / v0['dino'] + tv.tv_loss('mmd_rbf', fz, cal[1][:8].argmax(1), tvs) / v0['mmd_rbf']
    loss.backward()
    gs = [w.grad, C.grad]
    print('loss', float(loss), 'grad norms', [float(g.norm()) for g in gs], flush=True)
    assert torch.isfinite(loss) and all(torch.isfinite(g).all() and g.norm() > 0 for g in gs), 'non-finite or zero gradient'
    res = de.main(de.Args(name='chk_dino_rbf', objective='dino_rbf', n=4, max_iters=2, budget_s=600, val_every_s=1e9, test_split='val', out_dir='/tmp/chk_dino_rbf', variants=True), ctx)
    assert all(map(lambda s: s == s, res['sigmas'])) and 'test_mmd_rbf' in res, res.keys()
    print('CHECK_OK dino_rbf', flush=True)


if __name__ == '__main__':
    main()
