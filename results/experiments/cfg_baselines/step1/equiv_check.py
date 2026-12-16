"""Tableau read-off of a DSS control vs the direct DSS multistep loop (historical gen_arm.multistep form) on 16 eval samples; prints rel L2."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
import backbones, tableau  # noqa: E402
from shooting import generate  # noqa: E402

model, ctl, src = sys.argv[1:4]
bb = backbones.load(model)
d = json.loads((ROOT / src).read_text())
dt, C = np.array(d["dt"]), np.tril(np.array(d["C"]), -1)
a, B, _ = tableau.load(ctl, bb.device)
with torch.no_grad():
    z, y = bb.eval_inputs(torch.arange(16))
    ours = bb.outputs(generate(bb, a, B, z, y))
    x, t, vs = z.clone(), 0.0, []
    for i in range(len(dt)):
        vs.append(bb.velocity(x, torch.tensor(t, device=x.device), y))
        w = list(C[i, :i]) + [1.0 - C[i, :i].sum()]
        x = x + float(dt[i]) * sum(float(wj) * vj for wj, vj in zip(w, vs))
        t += float(dt[i])
    ref = bb.outputs(bb.sample_from(x, 0.0))
print("REL_L2", ((ours.float() - ref.float()).norm() / ref.float().norm()).item())
