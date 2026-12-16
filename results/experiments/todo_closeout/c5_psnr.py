"""C5. BNS family (S4, causality only) vs S2 under the BNS paired loss and under MMD: PSNR to the teacher sample.

SiT-XL/2 (CFG 1.375), NFE 4, seeds 123-125. Controls:
  S2 MMD free endpoint, S4 MMD   : results/experiments/cfg_ablation/controls/g1.375_N4_mmd_{free,S4}_s<seed>.json
  S2 BNS loss, S4 BNS loss       : results/experiments/todo_closeout/controls/sit_4steps_bnsloss_{s2_freeendpoint,s4}_seed<seed>.json
  S2 paired MSE free endpoint    : results/experiments/cfg_ablation/controls/g1.375_N4_mse_free_s<seed>.json (side reference)
On the first n = 1000 test noises (teacher = Euler 250 sample of the same noise and class):
  pixel_psnr = mean over samples of 10 log10(255^2 / MSE_i) on the decoded uint8 images (0-255);
  latent_psnr = mean over samples of -10 log10(MSE_i) on the SD-VAE latents (the BNS loss is -mean log MSE_i, up to 10 / ln 10);
  latent_mse = mean over samples and elements (the paired-MSE cost). FID-50k / FD-DINOv2 come from each control's 50k score file.
Writes c5_psnr.json (rows) in the main checkout's results/experiments/todo_closeout/.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import analysis  # noqa: E402
import backbones  # noqa: E402
from provenance import stamp  # noqa: E402

MAIN = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
OUT = MAIN / "results/experiments/todo_closeout"
CFG = "results/experiments/cfg_ablation"
TC = "results/experiments/todo_closeout"
SEEDS, N = (123, 124, 125), 1000
ARMS = [  # (space, cost, control template, 50k score template)
    ("S2", "MMD", CFG + "/controls/g1.375_N4_mmd_free_s{s}.json", CFG + "/scores/g1.375_N4_mmd_free_s{s}_at1.375.json"),
    ("S4", "MMD", CFG + "/controls/g1.375_N4_mmd_S4_s{s}.json", CFG + "/scores/g1.375_N4_mmd_S4_s{s}_at1.375.json"),
    ("S2", "BNS loss", TC + "/controls/sit_4steps_bnsloss_s2_freeendpoint_seed{s}.json", TC + "/scores/sit_4steps_bnsloss_s2_freeendpoint_seed{s}_50k.json"),
    ("S4", "BNS loss", TC + "/controls/sit_4steps_bnsloss_s4_seed{s}.json", TC + "/scores/sit_4steps_bnsloss_s4_seed{s}_50k.json"),
    ("S2", "paired MSE", CFG + "/controls/g1.375_N4_mse_free_s{s}.json", CFG + "/scores/g1.375_N4_mse_free_s{s}_at1.375.json"),
]


@torch.no_grad()
def psnr(backbone, x: torch.Tensor, ref: torch.Tensor) -> dict:
    lat = (x.double() - ref.double()).flatten(1).square().mean(1)
    pix = []
    for i in range(0, len(x), backbone.sample_batch):
        a, b = (backbone.pixels(v[i:i + backbone.sample_batch]).double() for v in (x, ref))
        pix.append((a - b).flatten(1).square().mean(1))
    pix = torch.cat(pix)
    return dict(pixel_psnr=float((10 * torch.log10(255 ** 2 / pix)).mean()), latent_psnr=float((-10 * torch.log10(lat)).mean()),
                latent_mse=float(lat.mean()), bns_loss=float(lat.log().mean()))


def main():
    backbone = backbones.load("sit")
    data = backbone.split("test")
    noise, label, ref = data["noise"][:N], data["label"][:N], data["ref"][:N]
    rows = []
    for space, cost, ctl, score in ARMS:
        for s in SEEDS:
            path = MAIN / ctl.format(s=s)
            if not path.exists():
                print("missing", path, flush=True)
                continue
            saved = json.loads(path.read_text())
            vf = analysis.detached(analysis.as_point(saved, backbone.device).velocity())
            row = dict(space=space, cost=cost, seed=s, control=ctl.format(s=s), sigma_N=float(analysis.level(vf.t[-1])),
                       **psnr(backbone, analysis.samples(backbone, vf, noise, label), ref))
            sc = MAIN / score.format(s=s)
            if sc.exists():
                d = json.loads(sc.read_text())
                row.update(fid50k=d["fid"], fd_dinov2_50k=d.get("fd_dinov2"), score_file=score.format(s=s))
            rows.append(row)
            print(json.dumps(row), flush=True)
    OUT.joinpath("c5_psnr.json").write_text(json.dumps(stamp(dict(rows=rows, n=N, plain_name="BNS family under BNS loss vs MMD, SiT NFE 4",
                                                                  registry_row="none", definitions=__doc__)), indent=1))


if __name__ == "__main__":
    main()
