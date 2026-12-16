"""Ours (flow, ours3) vs official DSS flow loop (NeuralSolver flow_matching/neuralsolver.py:57-91) on SiT-XL/2 g1375c4: exact conversion, mask residual, DSS least-squares fit."""
import json
import os
import sys
import time
from functools import partial

os.environ['SIT_GUIDANCE'] = 'g1375c4'
R = '.'
for p in (f'{R}/sit_xl2/scripts', f'{R}/sit_xl2/distribution/scripts', f'{R}/sit_xl2/controlled/scripts'):
    sys.path.insert(0, p)

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from design import rollout as ours_rollout
from sit_common import DEV, load_model, make_pairs, velocity

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
OUT = f'{R}/formulations/results_sit.json'
FIT_CAP_S = 110.0


def dss_flow(net, x, y, dt, C, masked, grad=False):
    """Literal NeuralSolverSampler._impl_sampling (flow): raw dt, t from 0, N<=6 rows N-2, N-1 keep only j=i-1."""
    n = len(dt)
    t = torch.zeros((), device=x.device)
    vs = []
    for i in range(n):
        vs.append(checkpoint(velocity, net, x, t, y, use_reentrant=False) if grad else velocity(net, x, t, y))
        out = torch.zeros_like(x)
        s = 0.0
        for j in range(i):
            if masked and n <= 6 and i >= n - 2 and j != i - 1:
                continue
            out = out + C[i, j] * vs[j]
            s = s + C[i, j]
        out = out + (1 - s) * vs[-1]
        x = x + dt[i] * out
        t = t + dt[i]
    return x


def rel(a, b):
    return float((a - b).norm() / b.norm())


def batched(fn, noise, y, bs=32):
    with torch.no_grad():
        return torch.cat([fn(noise[i:i + bs], y[i:i + bs]) for i in range(0, len(noise), bs)])


def main():
    net = load_model()
    noise, y = make_pairs(77, 64, balanced=True)
    noise, y = noise.to(DEV), y.to(DEV)
    res = {}
    for name in ('g1375c4_s_mmd_N4', 'g1375c4_s_mmd_N6'):
        p = json.load(open(f'{R}/sit_xl2/controlled/controls/{name}.json'))
        n = p['n']
        dt = torch.tensor(p['dt'], dtype=torch.float32, device=DEV)
        C = torch.tensor(p['C'], dtype=torch.float32, device=DEV)
        w = dt.log()
        ref = batched(partial(ours_rollout, net, w=w, C=C, grad=False), noise, y)
        unmasked = batched(partial(dss_flow, net, dt=torch.softmax(w, 0), C=C, masked=False), noise, y)
        masked = batched(partial(dss_flow, net, dt=torch.softmax(w, 0), C=C, masked=True), noise, y)
        allowed = torch.tril(torch.ones(n, n, device=DEV), -1)
        if n <= 6:
            for i in (n - 2, n - 1):
                allowed[i, :i - 1] = 0
        dtp = torch.softmax(w, 0).clone().requires_grad_(True)
        Cp = (C * allowed).clone().requires_grad_(True)
        opt = torch.optim.Adam([dtp, Cp], lr=2e-3)
        t0, it, loss0 = time.time(), 0, None
        while time.time() - t0 < FIT_CAP_S:
            loss = (dss_flow(net, noise[:16], y[:16], dtp, Cp * allowed, True, grad=True) - ref[:16]).square().mean()
            loss0 = loss.item() if loss0 is None else loss0
            opt.zero_grad()
            loss.backward()
            opt.step()
            it += 1
        fitted = batched(partial(dss_flow, net, dt=dtp.detach(), C=(Cp * allowed).detach(), masked=True), noise, y)
        res[name] = dict(n=n, sum_dt=float(dt.sum()), dropped_entries={f'C[{i},{j}]': float(C[i, j]) for i in range(n) for j in range(i) if allowed[i, j] == 0 and C[i, j] != 0},
                         rel_ours_vs_dss_unmasked=rel(unmasked, ref), rel_ours_vs_dss_official_masked=rel(masked, ref),
                         rel_ours_vs_dss_fitted=rel(fitted, ref), fit_iters=it, fit_loss_first=loss0, fit_loss_last=loss.item(),
                         fitted_dt=dtp.detach().tolist(), fitted_C=(Cp * allowed).detach().tolist())
        print(name, {k: v for k, v in res[name].items() if not k.startswith('fitted_')}, flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)


if __name__ == '__main__':
    main()
