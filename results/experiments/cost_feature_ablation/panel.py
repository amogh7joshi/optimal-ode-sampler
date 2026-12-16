"""Image panel: one row per control (plus the teacher row), the same first K test noises in every row. Run from the repo root.

python results/experiments/cost_feature_ablation/panel.py --model edm2 --rows "A1 fixed=C1.json" "A1 free=C2.json" --out P.png
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import backbones  # noqa: E402
import control_spaces  # noqa: E402
import velocity_form  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", nargs="+", required=True, help="label=control.json")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--px", type=int, default=160)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bb = backbones.load(a.model)
    d = bb.split("test")
    z, y = d["noise"][:a.k], None if d["label"] is None else d["label"][:a.k]
    rows = [("teacher", d["ref"][:a.k])]
    with torch.no_grad():
        for spec in a.rows:
            label, path = spec.split("=", 1)
            rows.append((label, velocity_form.generate(bb, control_spaces.load(path, bb.device)[0], z, y)))
        tiles = [(label, bb.pixels(x).permute(0, 2, 3, 1).cpu().numpy()) for label, x in rows]
    lw, p = 130, a.px
    canvas = Image.new("RGB", (lw + a.k * p, len(tiles) * p), "white")
    draw = ImageDraw.Draw(canvas)
    for r, (label, imgs) in enumerate(tiles):
        draw.text((6, r * p + p // 2 - 6), label, fill="black")
        for c, img in enumerate(imgs):
            canvas.paste(Image.fromarray(np.ascontiguousarray(img)).resize((p, p), Image.LANCZOS), (lw + c * p, r * p))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(a.out)
    print(a.out)
