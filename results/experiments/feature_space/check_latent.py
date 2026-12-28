"""Is the raw-latent arm's failure the objective or a bug? MMD on raw latents and on DINOv2 features, and per-pixel latent statistics, of Euler, the three arms and the teacher
on the 1,000 test noises, against the 5,000-sample banks; plus an image panel (same noises, one row per sampler).

python results/experiments/feature_space/check_latent.py --nfe 4 --seed 123      (GPU, 24 GB is enough)"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import backbones  # noqa: E402
from evaluate import sampler  # noqa: E402
from provenance import stamp  # noqa: E402

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
SHOWN = 10

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nfe", type=int, required=True)
    ap.add_argument("--seed", type=int, default=123)
    n, s = vars(ap.parse_args()).values()
    from PIL import Image

    bb = backbones.load("sit", fast=False)
    data = bb.split("test")
    costs = {k: bb.cost(k) for k in ("latent", "dino")}
    banks = {k: torch.load(bb.data / f).cuda().double()[:5000] for k, f in dict(latent="bank5k_latent.pt", dino="bank10k.pt").items()}
    runs = {"Euler (start)": (None, "ab1")}
    for name, cost, home in (("DINOv2", "mmd", M / "query_placement"), ("CLIP", "mmd-clip", M / "feature_space"), ("raw latents", "mmd-latent", M / "feature_space")):
        runs[name] = (str(home / f"controls/sit_{n}steps_{cost}_fixedafs_firstsum_seed{s}.json"), None)
    out, rows = {}, []
    with torch.no_grad():
        for name in (*runs, "teacher"):
            if name == "teacher":
                x = data["ref"].float()
            else:
                f = sampler(bb, *runs[name], n)[0]
                x = torch.cat([f(z, y) for z, y in zip(data["noise"].split(50), data["label"].split(50))])
            out[name] = dict(**{f"mmd_{k}": float(c.mmd(c.features(bb, x).double(), banks[k])) for k, c in costs.items()}, latent_rms=float(x.square().mean().sqrt()),
                             neighbour_correlation=float((x[..., 1:] * x[..., :-1]).mean() / x.square().mean()))
            print(name, out[name], flush=True)
            rows.append(torch.cat(list(bb.pixels(x[:SHOWN])), dim=2))
    p = M / f"feature_space/check_latent_N{n}_s{s}"
    p.with_suffix(".json").write_text(json.dumps(stamp(dict(nfe=n, seed=s, noises=1000, samplers=out, plain_name="raw-latent arm check", registry_row="none")), indent=1))
    Image.fromarray(torch.cat(rows, dim=1).permute(1, 2, 0).cpu().numpy()).save(p.with_suffix(".png"))
