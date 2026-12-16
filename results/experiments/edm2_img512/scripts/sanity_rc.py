"""Running-cost sanity (<=10 min): teacher trajectories (512 bank noises, Heun-64), rollout(traj=[]) == rollout(), 3-iteration N4 MMD designs with C5 / C6 / C7 for s/iter and memory."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design_edm2 as de  # noqa: E402
import oc_edm2 as oc  # noqa: E402
import running_terms as rt  # noqa: E402

ctx = oc.load_ctx()
out = dict(traj=oc.make_teacher_traj(ctx, rt.TRAJ) if not rt.TRAJ.exists() else 'exists')
val = de.load_split(ctx, de.Args.refs_dir, 'val')
w0, C0, _ = oc.init_params('ddim', 4)
sig = oc.sigmas_from_w(torch.tensor(w0, dtype=torch.float32, device='cuda'))
C = torch.tensor(C0, dtype=torch.float32, device='cuda')
with torch.no_grad():
    a = oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], val[0][:16], val[1][:16], sig, C)
    traj = []
    b = oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], val[0][:16], val[1][:16], sig, C, traj=traj)
out['traj_rollout_maxabs'] = float((a - b).abs().max())
for c in rt.RUNNING:
    r = de.main(de.Args(name=f'sanity_rc_{c}', n=4, objective='mmd', running=c, lam_run=1.0, max_iters=3, val_every_s=1e9, test_split='val', out_dir=str(oc.X / 'running_v2' / 'sanity')), ctx)
    out[c] = {k: r[k] for k in ('iters', 's_per_iter', 'peak_mem_gb', 'running_init', 'val_init', 'val_best', 'gpu_min', 'extra_nfe_per_sample_iter')}
print(json.dumps(out, indent=1), flush=True)
json.dump(out, open(oc.X / 'running_v2' / 'sanity.json', 'w'), indent=1)
