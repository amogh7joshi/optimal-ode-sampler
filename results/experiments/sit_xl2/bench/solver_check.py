"""Convergence-order check of the new gen_arm_dev solvers: terminal MSE vs dopri5 ref on 64 test samples (g15c3)."""
import json
import sys

sys.path.insert(0, 'sit_xl2/bench/scripts')

import numpy as np
import torch

import gen_arm_dev as g
from sit_common import DEV, ROOT, load_model

net = load_model()
r = torch.load(f'{ROOT}/refs.pt')['test']
x0, y, ref = r['noise'][:64].to(DEV), r['y'][:64].to(DEV), r['ref'][:64].to(DEV)
out = {}
for arm in ['euler', 'heun', 'midpoint', 'ab2', 'ab3', 'ab4', 'ipndm', 'dpmpp2m', 'unipc3', 'vab2_on_ours3_N5_dist']:
    ns = [4, 8, 16, 32, 64] if '_on_' not in arm else [5]
    out[arm] = {}
    for n in ns:
        name = arm if '_on_' in arm else f'{arm}_N{n}'
        if arm == 'euler':
            spec = g.arm_spec(name)
        else:
            spec = g.arm_spec(name)
        if isinstance(spec[0], str):
            z = g.run_solver(net, x0, y, spec[0], spec[1], 1.5, False)
        else:
            z = g.multistep(net, x0, y, *spec, 1.5, False)
        out[arm][n] = float(((z - ref) ** 2).mean())
    if len(ns) > 1:
        m = [out[arm][n] for n in ns]
        out[arm]['order'] = [float(np.log2(m[i] / m[i + 1]) / 2) for i in range(len(m) - 1)]
    print(arm, out[arm], flush=True)
# variable-step AB on a uniform grid must equal the constant-step version
dt = np.full(6, 1 / 6)
out['vab_uniform_maxdiff'] = float(max(abs(g.variable_ab_matrix(dt, 3) - g.fixed_ab_matrix(3, 6)).max(), abs(g.variable_ab_matrix(dt, 2) - g.fixed_ab_matrix(2, 6)).max()))
json.dump(out, open(f'{ROOT}/bench/solver_check.json', 'w'), indent=1)
