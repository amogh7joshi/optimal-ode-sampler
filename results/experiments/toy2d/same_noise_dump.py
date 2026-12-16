"""Same-noise dump for the figure: first 2000 rows of eval noise set seed 101 (torch.randn(10000, 2, Generator().manual_seed(101))[:2000], the rows base.py yeval used), per model:
heun128 teacher endpoint, ours selected x_N, matched paired-MSE (fit seed 1) x_N, DSS x_N (flow) / GAS x_N (diffusion, from out/*_gas.pt yeval); plus 10k data samples (seed 201). Usage: DS=<ds> python same_noise_dump.py"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import core
from core import N, Tableau, heun, rho_grid
import diag
import eval10k

DS = core.DS
DIR = f'{DS}/diag'
NPTS, NLINES = 2000, 30
BASE = dict(flow='dss', diffusion='gas')


def main():
    res = json.load(open(f'{DIR}/diag_results.json'))
    z = torch.randn(10000, 2, generator=torch.Generator().manual_seed(101))[:NPTS]
    out = dict(noise=z.numpy(), data=eval10k.data(DS, 10000, 201))
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    for ax, (name, D) in zip(axes, diag.models().items()):
        cb = res[name]['chosen']
        meth = {}
        with torch.no_grad():
            meth['teacher_heun128'] = heun(D, z, rho_grid(128)).numpy()
            for lab, path in ((f'ours_{cb}', f'{DIR}/{name}_{cb}.pt'), ('mse_matched_s1', f'{DIR}/matched_mse/{name}_s1.pt')):
                T = Tableau(rho_grid(N))
                T.load_state_dict(torch.load(path))
                meth[lab] = T(D, z).numpy()
        meth[BASE[name]] = torch.load(f'{DS}/out/{name}_{BASE[name]}.pt')['yeval'][101][:NPTS].numpy()
        for k, v in meth.items():
            out[f'{name}_{k}'] = v
        ax.scatter(*out['data'].T, s=1, c='0.8', label='data (10k)')
        t = meth['teacher_heun128']
        for k, c in zip(meth, ('k', 'tab:red', 'tab:blue', 'tab:green')):
            ax.scatter(*meth[k].T, s=2, c=c, label=k, alpha=0.6)
            if k != 'teacher_heun128':
                for i in range(NLINES):
                    ax.plot([t[i, 0], meth[k][i, 0]], [t[i, 1], meth[k][i, 1]], c=c, lw=0.5)
        ax.set_title(f'{DS} {name} (lines: teacher endpoint -> method point, first {NLINES} noises)')
        ax.legend(markerscale=5, fontsize=8)
        ax.set_aspect('equal')
    np.savez(f'{DIR}/same_noise_dump.npz', **out)
    fig.savefig(f'{DIR}/same_noise_dump.png', dpi=120, bbox_inches='tight')
    print(sorted(out), flush=True)


if __name__ == '__main__':
    main()
