"""Merge stat shards into FID (vs the dataset ref) per arm, append to results.jsonl, delete the shards. Only arms whose seed shards cover 0..expect_n-1 are merged."""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import scipy.linalg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffq  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--stats", default=str(ffq.F / "stats" / ffq.DS))
p.add_argument("--results", default=str(ffq.F / "results.jsonl"))
p.add_argument("--expect-n", type=int, default=50000)
a = p.parse_args()
groups = collections.defaultdict(list)
for f in sorted(Path(a.stats).glob("*__*.npz")):
    groups[f.name.split("__")[0]].append(f)
ref = np.load(ffq.ec.REF_NPZ)
for key, files in groups.items():
    ds = [np.load(f) for f in files]
    starts = sorted((int(f.stem.split("__")[1]), int(d["n"])) for f, d in zip(files, ds))
    if starts[0][0] != 0 or any(starts[i][0] + starts[i][1] != starts[i + 1][0] for i in range(len(starts) - 1)) or sum(n for _, n in starts) != a.expect_n:
        print(f"{key} incomplete {starts}", flush=True)
        continue
    n = a.expect_n
    s = sum(d["s"] for d in ds)
    o = sum(d["o"] for d in ds)
    mu = s / n
    sigma = (o - n * np.outer(mu, mu)) / (n - 1)
    sq, _ = scipy.linalg.sqrtm(sigma @ ref["sigma"], disp=False)
    fid = float(np.square(mu - ref["mu"]).sum() + np.trace(sigma + ref["sigma"] - 2 * np.real(sq)))
    meta = json.loads(str(ds[0]["meta"]))
    rec = dict(dataset=ffq.DS, method=meta["method"], nfe=meta["nfe"], fid=fid, n=n, seeds=f"0-{n - 1}", schedule=meta["schedule"], afs=meta["afs"], source=meta["source"], code=meta["code"],
               notes=f"seeds 0-{n - 1} only, no min-of-3; sharded stats merge; {meta['notes']}")
    ffq.ec.log_result(a.results, **rec)
    print(key, f"fid={fid:.3f}", flush=True)
    for f in files:
        f.unlink()
