"""Generate FID statistic shards (no image archives): units 'name:nfe[:afs]@start+n' -> stats/DS/<method>_N<nfe>__<start>.npz holding n, feature sum, feature outer-product sum, meta. Arms as in edm_cifar/run_arms.py."""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffq  # noqa: E402

ec, oc_edm = ffq.ec, ffq.oc_edm
p = argparse.ArgumentParser()
p.add_argument("--units", required=True)
p.add_argument("--batch", type=int, default=250)
p.add_argument("--stats", default=str(ffq.F / "stats" / ffq.DS))
a = p.parse_args()
Path(a.stats).mkdir(parents=True, exist_ok=True)
net = ec.load_net()
with open(ec.INCEPTION_PKL, "rb") as f:
    det = pickle.load(f).to("cuda")


def build(name, nfe, afs):
    if name == "edm_heun":
        return (lambda n, x: ec.edm_heun(n, x, (nfe + 1) // 2)), "polynomial rho 7, sigma_N=0", "NVlabs/edm generate.py edm_sampler", "official", ""
    if name.startswith("ctl_"):
        ctl, fn = oc_edm.control_sampler(name[4:], nfe)
        keys = ("init", "objective", "budget_s", "gpu_min_total", "calib_n", "teacher_nfe_per_sample", "teacher_samples", "val_best_raw")
        notes = ", ".join(f"{k} {ctl[k]}" for k in keys if k in ctl)
        return fn, "learned log-sigma steps " + " ".join(f"{s:.4g}" for s in ctl["sigmas"]), "ours: edm_cifar/scripts/design_edm.py + oc_edm.rollout", "ours", notes
    return ec.diff_sampler(name, nfe, afs), ec.describe(name), "zju-pi/diff-sampler diff-solvers-main", "official", ""


@torch.no_grad()
def stats(images, batch=500):
    s = torch.zeros([2048], dtype=torch.float64, device="cuda")
    o = torch.zeros([2048, 2048], dtype=torch.float64, device="cuda")
    for i in range(0, len(images), batch):
        x = torch.from_numpy(images[i:i + batch]).permute(0, 3, 1, 2).to("cuda")
        f64 = det(x, return_features=True).to(torch.float64)
        s += f64.sum(0)
        o += f64.T @ f64
    return s.cpu().numpy(), o.cpu().numpy()


for unit in a.units.split(","):
    arm, rng = unit.split("@")
    start, n = (int(v) for v in rng.split("+"))
    parts = arm.split(":")
    name, nfe, afs = parts[0], int(parts[1]), len(parts) > 2 and parts[2] == "afs"
    fn, sched, code, source, notes = build(name, nfe, afs)
    t0 = time.time()
    imgs = ec.gen(fn, net, list(range(start, start + n)), a.batch)
    t1 = time.time()
    s, o = stats(imgs)
    method = name + ("_afs" if afs else "")
    meta = dict(method=method, nfe=nfe, schedule=sched, afs=afs, source=source, code=code, notes=notes)
    np.savez(f"{a.stats}/{method}_N{nfe}__{start}.npz", n=n, s=s, o=o, meta=json.dumps(meta))
    print(f"{unit} gen_s={t1 - t0:.1f} stat_s={time.time() - t1:.1f} s_per_img_nfe={(t1 - t0) / n / nfe:.5f}", flush=True)
