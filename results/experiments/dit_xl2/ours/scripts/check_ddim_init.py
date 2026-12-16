"""Gate: DDIM-init rollout of oc_dit equals the classical euler_N<n> arm of gen_arm_dit (16 noises, rel L2 < 1e-4), also through the ctl_ arm path with a written DDIM control."""
import json
import sys

sys.path.insert(0, 'dit_xl2/ours/scripts')

import numpy as np
import torch

import oc_dit as oc
import gen_arm_dit as gd
from dit_common import DEV, DiTEDM, load_model, make_pairs


def main():
    net = load_model()
    dn = DiTEDM(net, 1.5)
    noise, y = [t[:16].to(DEV) for t in make_pairs(20, 50000, balanced=True)]
    worst = 0.0
    for n in (3, 4, 5, 6):
        w0, C0 = oc.init_params(n)
        sig = oc.sigmas_from_w(torch.tensor(w0, dtype=torch.float32, device=DEV))
        C = torch.tensor(C0, dtype=torch.float32, device=DEV)
        ours = oc.rollout(net, noise, y, sig, C)
        ref = gd.solve(dn, noise, y, f'euler_N{n}')
        name = f'check_ddim_N{n}'
        json.dump(dict(n=n, sigmas=sig.tolist(), C=C0.tolist(), xi=None), open(f'{oc.CONTROLS}/{name}.json', 'w'))
        via = gd.solve(dn, noise, y, f'ctl_{name}')
        r1 = float((ours - ref).norm() / ref.norm())
        r2 = float((via - ref).norm() / ref.norm())
        print(f'N={n} rel_L2 rollout_vs_euler={r1:.3e} ctl_arm_vs_euler={r2:.3e} sigma_end={float(sig[-1]):.5f}', flush=True)
        worst = max(worst, r1, r2)
    assert worst < 1e-4, worst
    print('GATE PASS worst', worst)


if __name__ == '__main__':
    main()
