"""Image panel, default vs combined recipe from the same 8 evaluation noises (SiT): confirm/panel_sit.png. GPU (fits 24 GB)."""
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import backbones  # noqa: E402
from evaluate import sampler  # noqa: E402

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
CELLS = [(4, "s2_afs", "S2 + AFS, 4 steps"), (6, "s2_freeendpoint", "S2, 6 steps"), (6, "s4", "S4, 6 steps")]
INDEX = torch.tensor([207, 360, 387, 974, 88, 979, 417, 279])  # class = index % 1000

if __name__ == "__main__":
    bb = backbones.load("sit", fast=False)
    z, y = bb.eval_inputs(INDEX)
    rows = []
    for n, arm, title in CELLS:
        for recipe, path in (("default", M / f"converged_reruns/controls/sit_{n}steps_mmd_{arm}_seed123.json"),
                             ("combined", M / f"hparam_tuning/confirm/controls/sit_{n}steps_mmd_{arm}_combined_seed123.json")):
            with torch.no_grad():
                x = sampler(bb, str(path), None, None)[0](z, y)
                rows.append((f"{title}: {recipe}", torch.cat([bb.pixels(c) for c in x.split(2)]).cpu()))
    label = 22
    canvas = Image.new("RGB", (256 * len(INDEX), (256 + label) * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for r, (title, images) in enumerate(rows):
        draw.text((6, r * (256 + label) + 5), title + " (seed 123)", fill="black")
        for c, im in enumerate(images):
            canvas.paste(Image.fromarray(im.permute(1, 2, 0).numpy()), (256 * c, r * (256 + label) + label))
    canvas.save(M / "hparam_tuning/confirm/panel_sit.png")
