"""A1 (free) vs A2 (fixed endpoint at the free arm's start, backbone.a_end) after one optimizer step of shooting.learn_space:
the two must differ only in the terminal coordinate. Run from the repo root:
python results/experiments/endpoint/check_first_step.py --model toy_moons_flow --nfe 4 --out results/experiments/endpoint/checks/first_step_toy_moons_flow.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
import backbones
import shooting

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--nfe", type=int, default=4)
ap.add_argument("--seed", type=int, default=123)
ap.add_argument("--out", required=True)
args = ap.parse_args()
bb = backbones.load(args.model)
res = {}
for arm, fixed in (("A1", False), ("A2", True)):
    torch.manual_seed(0)
    point, _ = shooting.learn_space(bb, args.nfe, args.seed, "S2_full_history", steps=1, fixed_endpoint=fixed)
    res[arm] = dict(log_a=point.params["log_a"].detach().double().cpu(), free_B=point.params["free_B"].detach().double().cpu(), a=point.denoiser().a.detach().cpu())
start = torch.tensor(bb.grid(args.nfe), dtype=torch.float64)
out = dict(model=args.model, nfe=args.nfe, seed=args.seed, a_end=bb.a_end,
           max_abs_diff_log_a_nonterminal=float((res["A1"]["log_a"][:-1] - res["A2"]["log_a"]).abs().max()),
           max_abs_diff_free_B=float((res["A1"]["free_B"] - res["A2"]["free_B"]).abs().max()),
           A1_a_N_after_step=float(res["A1"]["a"][-1]), A2_a_N_after_step=float(res["A2"]["a"][-1]), start_a_N=float(start[-1]),
           A1_moved_nonterminal_log_a=float((res["A1"]["log_a"][:-1] - start[1:-1].log()).abs().max()))
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(out, indent=1))
print(json.dumps(out))
