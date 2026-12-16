"""Sharded Heun-500 references: --split S --shard i --nshards k writes refs/DS/S_p<i>.pt; --merge S concatenates the parts into S.pt (seeds identical to make_refs_edm.py)."""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffq  # noqa: E402

ec, oc_edm = ffq.ec, ffq.oc_edm
p = argparse.ArgumentParser()
p.add_argument("--split", default="")
p.add_argument("--shard", type=int, default=0)
p.add_argument("--nshards", type=int, default=1)
p.add_argument("--merge", default="")
p.add_argument("--n", type=int, default=0)
p.add_argument("--steps", type=int, default=500)
p.add_argument("--batch", type=int, default=250)
p.add_argument("--out-dir", default=str(oc_edm.REFS))
a = p.parse_args()
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
if a.merge:
    parts = sorted(out.glob(f"{a.merge}_p*.pt"), key=lambda q: int(q.stem.split("_p")[1]))
    ds = [torch.load(q) for q in parts]
    merged = dict(seeds=sum((d["seeds"] for d in ds), []), noise=torch.cat([d["noise"] for d in ds]), ref=torch.cat([d["ref"] for d in ds]), teacher=ds[0]["teacher"], steps=ds[0]["steps"])
    torch.save(merged, out / f"{a.merge}.pt")
    for q in parts:
        q.unlink()
    print(f"merged {a.merge} n={len(merged['seeds'])}", flush=True)
    sys.exit()
start, n = oc_edm.SPLIT_SEEDS[a.split]
n = a.n or n
per = -(-n // a.nshards)
seeds = list(range(start + a.shard * per, start + min(n, (a.shard + 1) * per)))
net = ec.load_net()
t0 = time.time()
noise, ref = [], []
for i in range(0, len(seeds), a.batch):
    z = oc_edm.seed_noise(seeds[i:i + a.batch])
    with torch.no_grad():
        ref.append(ec.edm_heun(net, z, a.steps).float().cpu())
    noise.append(z.cpu())
torch.save(dict(seeds=seeds, noise=torch.cat(noise), ref=torch.cat(ref), teacher=oc_edm.TEACHER, steps=a.steps), out / f"{a.split}_p{a.shard}.pt")
print(f"refs {a.split} shard {a.shard} n={len(seeds)} steps={a.steps} {time.time() - t0:.1f}s", flush=True)
