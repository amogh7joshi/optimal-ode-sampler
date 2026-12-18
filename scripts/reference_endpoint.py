"""Reference truncation (experiment B): the backbone's accurate reference solver stopped at each terminal level sigma, scored.

python scripts/reference_endpoint.py --model edm2 --sigmas 0.002,0.005,0.01,0.02,0.03,0.05,0.08 --count 10000 --out DIR
python scripts/reference_endpoint.py --model sit --sigmas 0.00001,0.002,0.005,0.01,0.02,0.03,0.05,0.08 --count 10000 --out DIR

Diffusion backbones (EDM2): Heun on the 64-step rho-7 grid (127 NFE in full), final_ours/edm2/sigmaN trunc_batch semantics.
Flow backbones (SiT): the paper's Euler-250 gate, uniform t_i = i / 250 from t_0 = 0. Off-grid levels: one step of the same
solver from the last grid state with level >= sigma (src/endpoint.py). Both the raw state at sigma ("raw") and D(x; sigma)
("den") are scored with the backbone's Scorer (FID + FD-DINOv2 for images) on the --noise set: val (default) = the paper's
FID-10k validation noise (backbone.val_inputs), eval = the standard 50k evaluation set. One pass serves every sigma; the
grid (step count) is the same for all of them.
--labels random (default "default" = the backbone's own labels, e.g. SiT index % 1000): the class labels are drawn uniformly from
1000 classes with a fixed generator (seed LABEL_SEED, one table indexed by sample index); the noise is unchanged. Writes DIR/results.json; no samples or features are kept.
--mmd-batches K (default 0 = off): also the training objective, the backbone's cost (DINOv2 MMD against data/training/<model>/bank.pt,
unbiased, fp64 kernel sums), on the first K batches of --mmd-batch-size samples of the same pass; mean and std over the K batches.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import backbones
import endpoint
from provenance import stamp

LABEL_SEED, CLASSES = 20261215, 1000  # --labels random: torch.randint(1000, (count,), generator=manual_seed(LABEL_SEED))
STATE = ("pool", "spatial", "dino", "features", "probs", "clips", "points")  # per-set statistics of the Scorers (metrics.py)


class Scorers:
    """One Scorer's networks shared by several sample sets: each set keeps its own statistics, swapped in around update()."""

    def __init__(self, backbone, keys, dino: bool):
        self.base = backbone.scorer(dino)
        fresh = {k: getattr(self.base, k) for k in STATE if hasattr(self.base, k)}
        self.state = {key: copy.deepcopy(fresh) for key in keys}

    def swap(self, key):
        for k, v in self.state[key].items():
            setattr(self.base, k, v)

    def update(self, key, outputs, labels=None):
        self.swap(key)
        self.base.update(outputs, labels)
        self.state[key] = {k: getattr(self.base, k) for k in self.state[key]}

    def result(self, key) -> dict:
        self.swap(key)
        return self.base.result()


@torch.no_grad()
def main(model: str, sigmas: list[float], count: int, noise: str, dino: bool, out: str, mmd_batches: int = 0, mmd_batch_size: int = 32, labels: str = "default") -> None:
    start, bb = time.time(), backbones.load(model)
    if not endpoint.is_flow(bb):  # final_ours trunc ran with matmul TF32 off (check_edm2 import), cudnn TF32 on; the SiT gate with both on
        torch.backends.cuda.matmul.allow_tf32 = False
    assert noise == "eval" or count <= backbones.VAL_COUNT, f"the validation noise set has {backbones.VAL_COUNT} entries"
    inputs = bb.eval_inputs if noise == "eval" else bb.val_inputs
    if labels == "random":
        table = torch.randint(CLASSES, (count,), generator=torch.Generator().manual_seed(LABEL_SEED))
        base = inputs

        def inputs(index):
            z, y = base(index)
            return z, y if y is None else table[index.cpu()].to(y.device)
    keys = [(kind, s) for kind in ("raw", "den") for s in sigmas]
    scorers, nfe = Scorers(bb, keys, dino), {}
    n_mmd = mmd_batches * mmd_batch_size
    assert n_mmd <= count, "the MMD batches must lie inside the scored samples"
    cost, feats = (bb.cost(), {key: [] for key in keys}) if n_mmd else (None, None)
    for index in torch.arange(count).split(bb.sample_batch):
        z, y = inputs(index)
        keep = int((index < n_mmd).sum())
        for s, (x, d, k) in endpoint.truncated(bb, z, y, sigmas).items():
            nfe[s] = k
            scorers.update(("raw", s), bb.outputs(x), y)
            scorers.update(("den", s), bb.outputs(d), y)
            if keep:
                feats[("raw", s)].append(cost.features(bb, x[:keep]).double().cpu())
                feats[("den", s)].append(cost.features(bb, d[:keep]).double().cpu())
        print(f"{int(index[-1]) + 1}/{count} {time.time() - start:.0f}s", flush=True)
    objective = {}
    if n_mmd:
        bank = torch.load(bb.data / "bank.pt").double().to(bb.device)
        for key in keys:
            f = torch.cat(feats[key]).to(bb.device)
            per = torch.stack([cost.mmd(b, bank) for b in f.split(mmd_batch_size)]).cpu()
            objective[key] = dict(mmd_mean=float(per.mean()), mmd_std=float(per.std()), mmd_batches=mmd_batches, mmd_batch_size=mmd_batch_size,
                                  mmd_bank=str(bb.data / "bank.pt"))
    rows = {}
    for kind, s in keys:
        rows[f"{kind}_sigma{s:g}"] = dict(kind={"raw": "x at sigma", "den": "D(x; sigma)"}[kind], sigma=s, t=1 / (1 + s), nfe_x=nfe[s],
                                         nfe_den=nfe[s] + (0 if endpoint.is_flow(bb) and s == 0 else 1), **scorers.result((kind, s)), **objective.get((kind, s), {}))
        print(json.dumps(rows[f"{kind}_sigma{s:g}"]), flush=True)
    seeds = f"{backbones.VAL_SEED}+ (backbone.val_inputs)" if noise == "val" else "standard eval set (backbone.eval_inputs)"
    tf32 = dict(matmul=torch.backends.cuda.matmul.allow_tf32, cudnn=torch.backends.cudnn.allow_tf32)
    result = dict(model=model, reference=endpoint.reference_solver(bb), tf32=tf32, noise=noise, seeds=seeds, **({} if labels == "default" else dict(labels=f"random uniform over {CLASSES} classes, seed {LABEL_SEED}")), count=count, rows=rows, seconds=round(time.time() - start))
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "results.json").write_text(json.dumps(stamp(result), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=backbones.BACKBONES, required=True)
    ap.add_argument("--sigmas", required=True, help="comma-separated stopping levels sigma (t = 1 / (1 + sigma))")
    ap.add_argument("--count", type=int, default=10000)
    ap.add_argument("--noise", choices=("val", "eval"), default="val")
    ap.add_argument("--no-dino", dest="dino", action="store_false")
    ap.add_argument("--out", required=True, help="output folder (results.json)")
    ap.add_argument("--mmd-batches", type=int, default=0, help="also the training objective on this many batches (0 = off)")
    ap.add_argument("--mmd-batch-size", type=int, default=32)
    ap.add_argument("--labels", choices=("default", "random"), default="default", help="class labels: the backbone's own, or uniform random (LABEL_SEED)")
    a = ap.parse_args()
    main(a.model, [float(s) for s in a.sigmas.split(",")], a.count, a.noise, a.dino, a.out, a.mmd_batches, a.mmd_batch_size, a.labels)
