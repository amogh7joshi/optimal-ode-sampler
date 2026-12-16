"""Correctness gate: each solver at N=100 must give latent MSE < 1e-3 to dopri5 on 64 test pairs and improve over N=10."""
import json
import sys

import torch

from sota_common import METHODS, OUT, ROOT, sample_sota
from sit_common import load_model, sample, uniform_controls

refs = torch.load(f'{ROOT}/refs.pt')['test']
noise, y, ref = refs['noise'][:64], refs['y'][:64], refs['ref'][:64]
net = load_model()
res, ok = {}, True
base = {n: float((sample(net, noise, y, *uniform_controls(n, 0.0), 32) - ref).pow(2).mean()) for n in (10, 100)}
print('euler baseline', base, flush=True)
for m in METHODS:
    mse = {n: float((sample_sota(net, noise, y, m, n, 32) - ref).pow(2).mean()) for n in (10, 100)}
    passed = mse[100] < 1e-3 and mse[100] < mse[10]
    ok = ok and passed
    res[m] = dict(mse_N10=mse[10], mse_N100=mse[100], passed=passed)
    print(m, res[m], flush=True)
json.dump(dict(euler_baseline=base, results=res, passed=ok), open(f'{OUT}/gate.json', 'w'), indent=1)
print('GATE', 'PASS' if ok else 'FAIL', flush=True)
sys.exit(0 if ok else 1)
