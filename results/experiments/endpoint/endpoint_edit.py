"""Endpoint-only edit of a learned S2 control: set sigma_N to a given value, every other S2 coordinate fixed
(free log a_1..a_{N-1} and free B unchanged; the row-sum-determined weight absorbs the change, i.e. the S2 direction).

python results/experiments/endpoint/endpoint_edit.py CONTROL SIGMA OUT
"""
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
import control_spaces

src, sigma, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
saved = json.loads(Path(src).read_text())
assert saved["space"] == "S2_full_history" and "fixed_endpoint" not in saved["constants"], "needs a free-endpoint S2 control"
point = control_spaces.restore(saved, dtype=torch.float64)
with torch.no_grad():
    point.tab.log_a[-1] = math.log(sigma)
meta = {k: v for k, v in saved.items() if k not in ("params", "constants", "velocity_form", "denoiser_form", "space")}
control_spaces.save(out, point, **meta, edited_from=src, edit=f"sigma_N {saved['denoiser_form']['a'][-1]:.6g} -> {sigma:g}, other S2 coordinates fixed")
print(out, point.denoiser().a[-1].item())
