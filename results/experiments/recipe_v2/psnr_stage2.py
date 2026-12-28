"""PSNR to the teacher sample for Directive F Stage 2 (SiT, NFE 4, 1,000 test noises): S2 and S4 under the BNS loss and under MMD, and the paired-MSE / fixed-
endpoint S2 arms. Measures and definitions of todo_closeout/c5_psnr.py (decoded 8-bit pixels, latents, means over samples). Writes recipe_v2/psnr_stage2.json. GPU."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "results/experiments/todo_closeout"))
import analysis  # noqa: E402
import backbones  # noqa: E402
from c5_psnr import psnr  # noqa: E402
from provenance import stamp  # noqa: E402

E = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/recipe_v2")
ARMS = ("mmd_s2_freeendpoint", "mmd_s4", "bnsloss_s2_freeendpoint", "bnsloss_s4", "latentmse_s2_freeendpoint", "latentmse_s2_fixedendpoint", "mmd_s2_fixedendpoint")

if __name__ == "__main__":
    bb, rows = backbones.load("sit"), []
    data = bb.split("test")
    with torch.no_grad():
        for arm in ARMS:
            for s in (123, 124, 125):
                saved = json.loads((E / f"controls/sit_4steps_{arm}_seed{s}.json").read_text())
                vf = analysis.detached(analysis.as_point(saved, bb.device).velocity())
                rows.append(dict(arm=arm, seed=s, sigma_N=float(analysis.level(vf.t[-1])), **psnr(bb, analysis.samples(bb, vf, data["noise"], data["label"]), data["ref"])))
                print(json.dumps(rows[-1]), flush=True)
    (E / "psnr_stage2.json").write_text(json.dumps(stamp(dict(rows=rows, n=1000, plain_name="PSNR to the teacher, SiT NFE 4", registry_row="none")), indent=1))
