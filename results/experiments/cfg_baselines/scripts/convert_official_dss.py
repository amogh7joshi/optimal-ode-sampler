"""Official-recipe DSS SiT checkpoints (sit_xl2/grid/dss/ckpt/dssgrid_sit_N<n>.pt: raw time deltas + coefficients, trained at CFG 1.0) -> tableau control
through the src DSS adapter (same NeuralSolver sampler class), so scripts/evaluate.py scores them on the src protocol. python convert_official_dss.py NFE OUT.json"""
import sys
from pathlib import Path
sys.path.insert(0, "/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/src")
import torch
import backbones, learned_baselines as lb

nfe, out = int(sys.argv[1]), Path(sys.argv[2])
bb = backbones.load("sit_cfg1.375")
m = lb.DSS(bb, nfe, out.with_suffix(".work"))
ck = torch.load(f"/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/sit_xl2/grid/dss/ckpt/dssgrid_sit_N{nfe}.pt", map_location="cpu", weights_only=False)
m.source.load_state_dict(ck["source"])
model = lb.Model.of(bb)
a, B, s = lb.read_off(m)
control = dict(model="sit_cfg1.0", method="dss_official_historical", nfe=nfe, seed=None, steps=ck["it"], family="flow", learned=m.state(),
               a=a, B=B, s=s, equivalence=lb.equivalence(m, model, a, B, s), source_ckpt=f"sit_xl2/grid/dss/ckpt/dssgrid_sit_N{nfe}.pt")
lb.save(out, control)
print(out, control["equivalence"])
