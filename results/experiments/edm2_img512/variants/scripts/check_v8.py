"""Finite-gradient and integration check for objective dino_mmd (V8) plus a regression run of the plain mmd objective, EDM2-S guid-fid, N4."""
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm2_img512/scripts')
import design_edm2 as de  # noqa: E402
import oc_edm2 as oc  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / 'check_tmp_v8'


def main():
    ctx = oc.load_ctx('cuda')
    shutil.rmtree(OUT, ignore_errors=True)
    base = dict(n=4, max_iters=2, mb=8, test_split='val', out_dir=str(OUT), variants=True, val_every_s=1e9)
    res = {}
    for k, obj in (('v8', 'dino_mmd'), ('mmd', 'mmd')):
        r = de.main(de.Args(name=f'chk_{k}', objective=obj, **base), ctx=ctx)
        res[k] = dict(val_init=r['val_init'], val_best=r['val_best'], sigmas=r['sigmas'], finite=bool(torch.isfinite(torch.tensor(r['sigmas'])).all() and torch.isfinite(torch.tensor(r['C'])).all()), changed=r['sigmas'] != oc.rho_sigmas(4).tolist() or any(any(x) for x in r['C']))
    json.dump(res, open(OUT.parent / 'logs' / 'check_v8_results.json', 'w'), indent=1)
    print(json.dumps(res, indent=1), flush=True)
    shutil.rmtree(OUT)


if __name__ == '__main__':
    main()
