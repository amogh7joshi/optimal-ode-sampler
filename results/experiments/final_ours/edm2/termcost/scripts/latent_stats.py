"""Latent statistics of the EDM2 termcost arms vs the Heun teacher on the 1000 held-out test noises (seed 123 EMA controls, N4/N6)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

OC = Path(__file__).resolve().parents[3].parent
sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
import structure as st  # noqa: E402

TC = OC / 'final_ours' / 'edm2' / 'termcost'
ARMS = {'mmd_free': ('final_ours/edm2/controls', 'finB'), 'mmd_fixed': ('final_ours/edm2/termcost/controls', 'tc_mmdfix'),
        'mse_free': ('final_ours/edm2/termcost/controls', 'tc_msefree'), 'mse_fixed': ('final_ours/edm2/termcost/controls', 'tc_msefix')}


def stats(y: torch.Tensor, ref: torch.Tensor) -> dict:
    y, ref = y.double(), ref.double()
    d = (y - ref).flatten(1)
    return dict(across_batch_var=float(y.var(0, unbiased=True).mean()), spatial_var=float(y.flatten(2).var(2, unbiased=True).mean()),
                paired_l2_mean=float(d.norm(dim=1).mean()), paired_l2_median=float(d.norm(dim=1).median()), paired_rmse=float(d.pow(2).mean().sqrt()),
                latent_mean_abs=float(y.mean().abs()), n=len(y))


def rollout_all(ctx, p, noise, labels, bs=50) -> torch.Tensor:
    a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device=st.DEV) for k in ('a', 'B', 'tau'))
    out = []
    with torch.no_grad():
        for i in range(0, len(noise), bs):
            out.append(st.tab_rollout(ctx['net'], ctx['gnet'], ctx['w'], noise[i:i + bs].to(st.DEV), labels[i:i + bs].to(st.DEV), a, B, tau).float().cpu())
    return torch.cat(out)


def main() -> None:
    ctx = st.oc.load_ctx(st.DEV)
    noise, labels, ref = st.de.load_split(ctx, str(st.oc.REFS), 'test')[:3]
    noise, labels, ref = noise.cpu(), labels.cpu(), ref.cpu()
    res = dict(refs=str(st.oc.REFS / 'test.pt'), definitions=dict(
        across_batch_var='variance over the batch per latent element (C,H,W), averaged over elements',
        spatial_var='per-sample per-channel variance over H,W, averaged over channels and samples',
        paired_l2='per-sample ||y - ref||_2 over the flattened latent (4x64x64), mean and median over samples',
        paired_rmse='sqrt(mean over all elements of (y - ref)^2)'), teacher=stats(ref, ref))
    grid = {}
    for n in (4, 6):
        for arm, (d, pre) in ARMS.items():
            p = json.load(open(OC / d / f'{pre}_N{n}_s123_ema.json'))
            y = rollout_all(ctx, p, noise, labels)
            res[f'N{n}_{arm}'] = dict(stats(y, ref), a_N=p['a'][-1])
            print(n, arm, res[f'N{n}_{arm}'], flush=True)
            if n == 4:
                grid[arm] = y[:4]
    grid['teacher'] = ref[:4]
    with torch.no_grad():
        rows = [st.ec.decode(ctx['encoder'], grid[k].to(st.DEV)).permute(0, 2, 3, 1).cpu().numpy() for k in ('mmd_free', 'mmd_fixed', 'mse_free', 'mse_fixed', 'teacher')]
    Image.fromarray(np.concatenate([np.concatenate(list(r), 1) for r in rows], 0)).save(TC / 'latent_stats_grid_N4_s123.png')
    res['grid'] = 'rows: mmd_free (FINAL B), mmd_fixed, mse_free, mse_fixed, teacher; cols: test noises 0-3; N4 s123 EMA'
    json.dump(res, open(TC / 'latent_stats.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
