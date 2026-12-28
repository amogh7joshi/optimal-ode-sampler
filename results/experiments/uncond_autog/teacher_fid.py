"""Directive J4: FID-50k of a baseline's own teacher on this model (what the student is trained to imitate), scored as every other row.

python results/experiments/uncond_autog/teacher_fid.py --teacher gas|dss --out SCORES.json [--count N]
gas: UniPC-20 (order 3, bh1, logSNR), the solver block of configs/edm/ffhq.yaml. dss: Euler-100 on uniform flow time.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import backbones  # noqa: E402
import learned_baselines as lb  # noqa: E402
from provenance import stamp  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--teacher", choices=("gas", "dss"), required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--count", type=int, default=50000)
a = ap.parse_args()

bb = backbones.load("edm2_uncond_autog")
scorer, model = bb.scorer(), lb.Model.of(bb)
method = lb.METHODS[a.teacher](bb, 4, a.out.with_suffix(".work"))
if a.teacher == "gas":
    cfg = method.config.teacher_solver_config
    net, calls = method.edm_model(model, cfg.t_eps), cfg.steps
    sample = lambda z: method.algs.uni_pc_sampler(net, z, cfg)[1]  # noqa: E731
else:
    target, calls = method.euler.EulerSampler(num_steps=100, step_fn=method.euler.ode_step_fn, **method.common).to("cuda"), 100
    sample = lambda z: target(lb.CondOnly(model), z, method.dummy_labels(len(z)))  # noqa: E731
with torch.no_grad():
    for index in torch.arange(a.count).split(bb.sample_batch):
        scorer.update(bb.outputs(sample(bb.eval_inputs(index)[0]).float()))
result = dict(model=bb.name, solver=f"teacher_{a.teacher}", nfe=calls, **scorer.result())
a.out.write_text(json.dumps(stamp(result), indent=1))
print(json.dumps(result))
