"""Terminal MSE to the Heun-500 reference on the 1000 held-out test noises (seeds 3000000+) for classical EDM solvers and every learned control; writes consolidated/fidelity_parts/edm.json."""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, 'results/experiments/edm_cifar/scripts')
import torch  # noqa: E402

import edm_common as ec  # noqa: E402
import oc_edm  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--limit", type=int, default=0)
p.add_argument("--out", default="consolidated/fidelity_parts/edm.json")
p.add_argument("--batch", type=int, default=500)
a = p.parse_args()

net = ec.load_net()
test = torch.load(f"{oc_edm.REFS}/test.pt")
noise, ref = test["noise"].cuda(), test["ref"].float().cuda()
if a.limit:
    noise, ref = noise[:a.limit], ref[:a.limit]
GRID = (2, 3, 4, 5, 6, 8, 10, 15, 20)
cases = []
for solver in ec.SOLVERS:
    for nfe in GRID:
        for afs in ((False, True) if solver == "ipndm" else (False,)):
            cases.append((f"{solver}{'_afs' if afs else ''}:{nfe}", nfe, lambda s=solver, k=nfe, f=afs: ec.diff_sampler(s, k, f)))
for nfe in (3, 5, 9, 15, 35):
    cases.append((f"edm_heun:{nfe}", nfe, lambda k=nfe: (lambda n, x: ec.edm_heun(n, x, (k + 1) // 2))))
for path in sorted(glob.glob(f"{oc_edm.CONTROLS}/*.json")):
    name = Path(path).stem
    n = json.load(open(path)).get("n")
    if n:
        cases.append((f"ctl_{name}", n, lambda nm=name, k=n: oc_edm.control_sampler(nm, k)[1]))
res = {}
for key, nfe, make in cases:
    t0 = time.time()
    try:
        fn = make()
        with torch.no_grad():
            z = torch.cat([fn(net, noise[i:i + a.batch]).float() for i in range(0, len(noise), a.batch)])
        res[key] = dict(nfe=nfe, mse=float((z - ref).pow(2).mean()), n_test=len(noise))
    except Exception as e:
        res[key] = dict(nfe=nfe, error=repr(e)[:200])
    print(key, res[key], f"{time.time() - t0:.1f}s", flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
