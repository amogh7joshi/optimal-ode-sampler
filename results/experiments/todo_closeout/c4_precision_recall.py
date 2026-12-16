"""C4. Precision / recall per training cost, SiT-XL/2 (CFG 1.375), NFE 4, S2 controls of the cost study (part A: MMD, energy distance,
paired DINOv2 features, paired latent MSE; free and fixed endpoint; seeds 123-125; paths from cost_feature_ablation/results.csv).

Improved precision / recall (Kynkaenniemi et al. 2019, k = 3) on DINOv2 ViT-L/14 CLS features (the FD-DINOv2 network and
preprocessing of src/metrics.py: bicubic antialiased resize to 224, ImageNet normalisation), computed by
src/metrics.precision_recall (ADM-protocol k-NN radii, fp16-rounded distances):
  reference = the 10,000 images of the ADM ImageNet-256 reference batch (data/references/imagenet256/VIRTUAL_imagenet256_labeled.npz);
  generated = the first 10,000 samples of the standard evaluation set (backbone.eval_inputs: noise seed 20, classes index % 1000).
Precision = share of generated samples inside the reference manifold; recall = share of reference images inside the generated one.
Training used DINOv2 ViT-B/14 features (MMD / energy / paired-feature costs), a different but related network: noted, not corrected.
Features are kept in memory only. python c4_precision_recall.py --endpoint free|fixed  -> c4_precision_recall_<endpoint>.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import analysis  # noqa: E402
import backbones  # noqa: E402
import metrics  # noqa: E402
from objective import DINO_REPO, MEAN, STD  # noqa: E402
from provenance import stamp  # noqa: E402

MAIN = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
OUT = MAIN / "results/experiments/todo_closeout"
N, K = 10000, 3


class Dino:
    def __init__(self):
        self.net = torch.hub.load(DINO_REPO, "dinov2_vitl14", source="local").cuda().eval().requires_grad_(False)
        self.mean, self.std = (torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in (MEAN, STD))

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        out = []
        for part in images.split(64):
            x = F.interpolate(part.cuda().float(), size=(224, 224), mode="bicubic", antialias=True) / 255
            out.append(self.net((x - self.mean) / self.std).float())
        return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", choices=("free", "fixed"), required=True)
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(MAIN / "results/experiments/cost_feature_ablation/results.csv"))
            if r["model"] == "sit" and r["part"] == "A" and r["nfe"] == "4" and r["endpoint"] == args.endpoint]
    assert len(rows) == 12, len(rows)
    backbone = backbones.load("sit")  # before DINOv2: diffusers needs its flash_attn mask applied first
    dino = Dino()
    ref_imgs = np.load(MAIN / "data/references/imagenet256/VIRTUAL_imagenet256_labeled.npz")["arr_0"]
    ref = torch.cat([dino(torch.from_numpy(ref_imgs[i:i + 500]).permute(0, 3, 1, 2)) for i in range(0, len(ref_imgs), 500)])
    floor_p, floor_r = metrics.precision_recall(ref[:5000], ref[5000:], K)  # reference half vs half: the sampling floor
    out_path = OUT / f"c4_precision_recall_{args.endpoint}.json"
    results = []
    for r in rows:
        saved = json.loads((MAIN / r["control"]).read_text())
        vf = analysis.detached(analysis.as_point(saved, backbone.device).velocity())
        feats = []
        for i in range(0, N, backbone.sample_batch):
            z, y = backbone.eval_inputs(torch.arange(i, min(i + backbone.sample_batch, N)))
            with torch.no_grad():
                x = analysis.vform.generate(backbone, vf, z, y)
            feats.append(dino(backbone.pixels(x)))
        p, rec = metrics.precision_recall(ref, torch.cat(feats), K)
        results.append(dict(cost=r["cost"].split(" ", 1)[1], endpoint=args.endpoint, seed=int(r["seed"]), control=r["control"],
                            sigma_N=float(r["sigma_N"]), precision=p, recall=rec, fid50k=float(r["FID_50k"]), fd_dinov2_50k=float(r["FD_DINOv2"])))
        print(json.dumps(results[-1]), flush=True)
        out_path.write_text(json.dumps(stamp(dict(rows=results, n_generated=N, n_reference=len(ref), k=K,
                                                  floor_reference_half_vs_half=dict(precision=floor_p, recall=floor_r),
                                                  plain_name="precision and recall per cost, SiT NFE 4", registry_row="none",
                                                  definitions=__doc__)), indent=1))


if __name__ == "__main__":
    main()
