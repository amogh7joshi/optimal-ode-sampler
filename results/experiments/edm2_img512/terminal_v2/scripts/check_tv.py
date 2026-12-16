"""Check: unit identities of the new terms, then 3-iteration designs of each new objective (test on the val split)."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import design_edm2 as de  # noqa: E402
import oc_edm2 as oc  # noqa: E402
import tv_terms as tv  # noqa: E402

torch.manual_seed(0)
a = torch.nn.functional.normalize(torch.randn(32, 768, device='cuda'), dim=-1)
b = torch.nn.functional.normalize(torch.randn(200, 768, device='cuda') + 0.3, dim=-1)
tv.ALPHA = 1.0
st = tv.tv_state('mmd_cls', b, torch.zeros(200, device='cuda'))
print('mmd_cls(alpha=1) - mmd2 =', float(tv.tv_loss('mmd_cls', a, torch.zeros(32, device='cuda'), st) - oc.mmd2(a, b)), flush=True)
tv.ALPHA = 0.5
st = tv.tv_state('sinkhorn', b, None)
print('sinkhorn eps', st['eps'], 'div(a,a-like)', float(tv.tv_loss('sinkhorn', b[:32], None, st)), 'div(a,b)', float(tv.tv_loss('sinkhorn', a, None, st)), flush=True)
cost = tv.sq_cost(a, b)
f = tv.sinkhorn_ot(cost, st['eps'])
print('sinkhorn plan non-uniform check: ot', float(f), 'mean cost', float(cost.mean()), 'min row cost', float(cost.min(1).values.mean()), flush=True)
st = tv.tv_state('mmd_rbf', b, None)
print('rbf sigmas', st['sigmas'], flush=True)
ctx = oc.load_ctx('cuda')
for obj in tv.TV_OBJECTIVES:
    r = de.main(de.Args(objective=obj, name=f'check_{obj}', n=4, budget_s=120, max_iters=3, test_split='val', out_dir=str(Path(__file__).resolve().parents[1] / 'check')), ctx=ctx)
    print(json.dumps({k: r[k] for k in ('name', 'val_init', 'val_best', 's_per_iter', 'peak_mem_gb', 'iters', f'test_{obj}', 'gpu_min')}), flush=True)
