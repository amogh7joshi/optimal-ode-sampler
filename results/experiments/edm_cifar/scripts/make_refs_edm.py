"""High-accuracy references for the solver design: EDM Heun (500 steps) from per-seed unit noise; writes refs/<split>.pt {seeds, noise, ref}."""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edm_common as ec  # noqa: E402
import oc_edm  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--splits", required=True)
p.add_argument("--n", type=int, default=0, help="override split size (sanity)")
p.add_argument("--seed-offset", type=int, default=0)
p.add_argument("--steps", type=int, default=500)
p.add_argument("--batch", type=int, default=1000)
p.add_argument("--out-dir", default=str(oc_edm.REFS))
a = p.parse_args()

net = ec.load_net()
Path(a.out_dir).mkdir(parents=True, exist_ok=True)
for split in a.splits.split(","):
    start, n = oc_edm.SPLIT_SEEDS[split]
    start += a.seed_offset
    seeds = list(range(start, start + (a.n or n)))
    t0 = time.time()
    noise, ref = [], []
    for i in range(0, len(seeds), a.batch):
        z = oc_edm.seed_noise(seeds[i:i + a.batch])
        with torch.no_grad():
            ref.append(ec.edm_heun(net, z, a.steps).float().cpu())
        noise.append(z.cpu())
    torch.save(dict(seeds=seeds, noise=torch.cat(noise), ref=torch.cat(ref), teacher=oc_edm.TEACHER, steps=a.steps), f"{a.out_dir}/{split}.pt")
    dt = time.time() - t0
    print(f"refs {split} n={len(seeds)} steps={a.steps} {dt:.1f}s ({dt / len(seeds) * 1000:.1f}s per 1000)", flush=True)
