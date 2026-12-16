"""Asymptotic convergence orders of the new solvers on a smooth mock field (CPU, float64); complements solver_check.py where the real SiT field is pre-asymptotic."""
import json
import sys

sys.path.insert(0, 'sit_xl2/bench/scripts')

import numpy as np
import torch

import gen_arm_dev as g


class Mock:
    def forward(self, x, t, y):
        tt = t.view(-1, *[1] * (x.dim() - 1))
        return -x * (1 + 0.5 * tt) + torch.sin(3 * tt + x)


net = Mock()
x0 = torch.randn(8, 4, dtype=torch.float64)
y = torch.zeros(8, dtype=torch.long)
z = x0.clone()
m = 8192
for i in range(m):
    f = lambda x, t: g.guided(net, x, t, y, 1.0, True)
    t = i / m
    k1 = f(z, t); k2 = f(z + 0.5 / m * k1, t + 0.5 / m); k3 = f(z + 0.5 / m * k2, t + 0.5 / m); k4 = f(z + 1 / m * k3, t + 1 / m)
    z = z + 1 / m / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
out = {}
ns = [8, 16, 32, 64, 128]
for arm in ['euler', 'heun', 'midpoint', 'ab2', 'ab3', 'ab4', 'ipndm', 'dpmpp2m']:
    errs = []
    for n in ns:
        spec = g.arm_spec(f'{arm}_N{n}')
        o = g.run_solver(net, x0, y, spec[0], spec[1], 1.0, True) if isinstance(spec[0], str) else g.multistep(net, x0, y, *spec, 1.0, True)
        errs.append(float((o - z).abs().max()))
    out[arm] = {'err': errs, 'order': [float(np.log2(errs[i] / errs[i + 1])) for i in range(len(errs) - 1)]}
for k in (2, 3):
    dt = np.array([0.1, 0.3, 0.2, 0.25, 0.15])
    out[f'vab{k}_uniform_maxdiff'] = float(abs(g.variable_ab_matrix(np.full(6, 1 / 6), k) - g.fixed_ab_matrix(k, 6)).max())
    errs = []
    for s in [1, 2, 4, 8, 16]:
        d = np.repeat(dt / s, s)
        o = g.multistep(net, x0, y, d, g.variable_ab_matrix(d, k), 1.0, True)
        errs.append(float((o - z).abs().max()))
    out[f'vab{k}_nonuniform'] = {'err': errs, 'order': [float(np.log2(errs[i] / errs[i + 1])) for i in range(len(errs) - 1)]}
for k, v in out.items():
    print(k, v)
json.dump(out, open('sit_xl2/bench/solver_check_mock.json', 'w'), indent=1)
