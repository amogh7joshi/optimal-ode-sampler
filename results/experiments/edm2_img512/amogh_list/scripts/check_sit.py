"""Finite-gradient check of the RBF cost through the SiT / FlowDCN rollout (arg: sit | fdcn)."""
import os
import sys

os.environ['SIT_GUIDANCE'] = 'g1375c4'
sys.path.insert(0, 'edm2_img512/amogh_list/scripts')
sys.path.insert(0, 'flowdcn/scripts')
sys.path.insert(0, 'sit_xl2/scripts')
sys.path.insert(0, 'sit_xl2/distribution/scripts')
sys.path.insert(0, 'sit_xl2/controlled/scripts')

import torch

from rbf_cost import rbf_mmd2, rbf_state
from dist_common import bank_feats, feats_grad, feats_nograd, load_dino, mmd2
from sit_common import load_vae

DEV = 'cuda'


def main():
    which = sys.argv[1]
    vae, dino = load_vae(), load_dino()
    if which == 'sit':
        import design2 as d
        from sit_common import load_model
        net = load_model()
        bank = bank_feats(dino)
        cal = torch.load(d.guided_path(f'{d.OUT}/refs_calib.pt'))['calib']
        roll = lambda w, C, noise, y: d.rollout_states(net, noise, y, w, C, True)[0][-1]  # noqa: E731
    else:
        import design_fdcn as d
        net = d.fc.load_model()
        bank = d.load_bank()
        cal = torch.load(f'{d.C_DIR}/refs_calib.pt')['calib']
        roll = lambda w, C, noise, y: d.rollout(net, noise, y, w, C, torch.zeros(len(w), device=DEV), True)  # noqa: E731
    st = rbf_state(bank)
    n = 4
    w = torch.full((n,), float(torch.log(torch.tensor(1.0 / n))), device=DEV, requires_grad=True)
    C = torch.zeros(n, n, device=DEV, requires_grad=True)
    z = roll(w, C * d.mask('ours3', n), cal['noise'][:8].to(DEV), cal['y'][:8].to(DEV))
    f = feats_grad(vae, dino, z)
    loss = rbf_mmd2(f, st)
    loss.backward()
    with torch.no_grad():
        cub = float(mmd2(feats_nograd(vae, dino, z.detach()), bank))
    print(which, 'rbf', float(loss), 'cubic', cub, 'sigmas', st['sigmas'], 'grad norms', float(w.grad.norm()), float(C.grad.norm()), flush=True)
    assert torch.isfinite(loss) and torch.isfinite(w.grad).all() and torch.isfinite(C.grad).all() and w.grad.norm() > 0 and C.grad.norm() > 0
    print('CHECK_OK', which, flush=True)


if __name__ == '__main__':
    main()
