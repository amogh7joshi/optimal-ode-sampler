"""Amplification g(t) of a local Euler error to the final room (finite perturbations), and grids equidistributing sqrt(a*g)."""
import json
import os
import sys
import time

sys.path.append('.')
sys.path.append('results/debug_visualizations/oc_steer/scripts')
sys.path.append('results/debug_visualizations/oc_sampler/schedule_v1/scripts')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from oc_steer import DEV, ISO, RUN_DIR, raycast
from render_views import crop_ceiling
from schedule_test import equidistributed_grid, make_noise, production_grid, rms, velocity
from src.inference.scene_pipeline import ScenePipeline, _build_dataset_conditioning

V1 = 'results/debug_visualizations/oc_sampler/schedule_v1'
OUT = 'results/debug_visualizations/oc_sampler/schedule_v2'
G_STEPS = 120
PROBE_T = (0.999, 0.99, 0.96, 0.9, 0.8, 0.6, 0.35, 0.1)
EPS = 0.01
NS = (10, 20, 30)
TEST_SEEDS = (10, 11)


def run_from(model, cond, x, grid, k0):
    for k in range(k0, len(grid) - 1):
        x = x - float(grid[k] - grid[k + 1]) * velocity(model, cond, x, float(grid[k]))
    return x


def amplification(model, cond, seed, grid):
    """Returns probe times, g values and a linearity check, perturbing along the local Euler error direction v_{k+1} - v_k."""
    idx = sorted({int(np.argmin(np.abs(grid[:-2] - t))) for t in PROBE_T})
    x = make_noise(seed)
    states = {}
    for k in range(len(grid) - 1):
        v = velocity(model, cond, x, float(grid[k]))
        if k in idx:
            states[k] = (x.clone(), v)
        if k - 1 in idx:
            states[k - 1] = (states[k - 1][0], states[k - 1][1], v)
        x = x - float(grid[k] - grid[k + 1]) * v
    x_end = x
    ts, gs, lin = [], [], None
    for k in idx:
        xk, vk, vk1 = states[k]
        d = vk1 - vk
        d = d / d.pow(2).mean().sqrt()
        dev = rms(run_from(model, cond, xk + EPS * d, grid, k), x_end)
        ts.append(float(grid[k]))
        gs.append(dev / EPS)
        if lin is None and grid[k] <= 0.9:
            lin = dict(t=float(grid[k]), g_eps=dev / EPS, g_eps_third=rms(run_from(model, cond, xk + EPS / 3 * d, grid, k), x_end) / (EPS / 3))
        print(f'seed {seed} t={grid[k]:.4f} g={dev / EPS:.3f}', flush=True)
    return np.array(ts), np.array(gs), lin


def plot_profiles(tm, a, gt, g, ag, grids):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    axs[0].plot(tm, a / a.max(), 'k-', label='a(t): local error rate (normalised)')
    axs[0].plot(tm, g / g.max(), 'tab:green', label='g(t): amplification to the final room (normalised)')
    axs[0].plot(gt, np.array(GT_RAW) / g.max(), 'o', color='tab:green')
    axs[0].plot(tm, ag / ag.max(), 'tab:purple', label='a(t) g(t) (normalised)')
    axs[0].set_yscale('log')
    axs[0].set_xlim(1, 0)
    axs[0].set_xlabel('t (1 = noise, 0 = room)')
    axs[0].legend(fontsize=8)
    for row, (name, color) in enumerate((('production', 'tab:blue'), ('equidistributed', 'tab:red'), ('adjoint_weighted', 'tab:purple'))):
        gr = np.array(grids[name]['20'])
        axs[1].plot(gr, np.full_like(gr, row), '|', color=color, markersize=16, markeredgewidth=1.5)
    axs[1].set_yticks([0, 1, 2], ['production', 'local error only', 'error x amplification'])
    axs[1].set_xlim(1, 0)
    axs[1].set_ylim(-0.7, 2.7)
    axs[1].set_xlabel('t, N = 20 step positions')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'panels', 'profiles_and_grids.png'), dpi=140)
    plt.close(fig)


def plot_errors(errors):
    fig, ax = plt.subplots(figsize=(5.8, 4.3))
    for name, color in (('uniform', 'tab:gray'), ('production', 'tab:blue'), ('equidistributed', 'tab:red'), ('adjoint_weighted', 'tab:purple')):
        per = np.array([[errors[name][str(n)][str(s)] for s in TEST_SEEDS] for n in NS])
        ax.plot(NS, per.mean(1), '-', color=color, label=name)
        for j in range(per.shape[1]):
            ax.plot(NS, per[:, j], 'o', color=color, markersize=4)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('N (Euler steps)')
    ax.set_ylabel('RMS error vs 240-step reference')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'panels', 'error_vs_N.png'), dpi=140)
    plt.close(fig)


def render_rooms(fields, errs):
    cols = [('reference', 'reference (240)'), ('production_10', 'production N=10'), ('adjoint_weighted_10', 'error x amplification N=10'),
            ('production_20', 'production N=20'), ('adjoint_weighted_20', 'error x amplification N=20')]
    fig, axs = plt.subplots(1, len(cols), figsize=(3.4 * len(cols), 3.8), squeeze=False, facecolor='white')
    for j, (name, title) in enumerate(cols):
        img = raycast(crop_ceiling(fields[name].float().to(DEV), 2.0), size=384, extent=92.0, elev=50.0, azim=45.0, iso=ISO)
        plt.imsave(os.path.join(OUT, 'renders', f'seed10_{name}.png'), img, cmap='gray', vmin=0, vmax=1)
        axs[0, j].imshow(img, cmap='gray', vmin=0, vmax=1)
        axs[0, j].set_title(f'{title}\nRMS {errs[name]:.4f}' if name in errs else title, fontsize=10)
        axs[0, j].axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'panels', 'rooms_seed10.png'), dpi=120)
    plt.close(fig)


GT_RAW = []


def main():
    t_start = time.time()
    for sub in ('panels', 'renders', 'fields'):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    v1 = json.load(open(os.path.join(V1, 'summary.json')))
    tm, a = np.array(v1['a_t']), np.array(v1['a_values'])
    pipeline = ScenePipeline(torch.device(DEV))
    pipeline.add_level('coarse', RUN_DIR, dataset_type='scannet', autoguidance=True)
    handle = pipeline.levels['coarse']
    model = handle.generator
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dataset_cond = _build_dataset_conditioning(handle, 1, torch.device(DEV))
    cond = {'dataset': dataset_cond} if dataset_cond is not None else None
    summary = dict(precision='fp32', g_steps=G_STEPS, eps=EPS)
    with handle.pipeline.ema_context():
        gmeas = []
        for seed in (0, 1):
            gt, g, lin = amplification(model, cond, seed, production_grid(G_STEPS))
            gmeas.append(g)
            summary[f'g_seed{seed}'] = dict(t=gt.tolist(), g=g.tolist(), linearity=lin)
            print(f'amplification seed {seed} done {time.time() - t_start:.0f}s', flush=True)
        g_mean = np.exp(np.mean(np.log(gmeas), 0))
        GT_RAW.extend(g_mean.tolist())
        g_t = np.exp(np.interp(tm[::-1], gt[::-1], np.log(g_mean)[::-1]))[::-1]
        ag = a * g_t
        grids = {name: {} for name in ('production', 'equidistributed', 'adjoint_weighted')}
        for n in NS:
            grids['production'][str(n)] = production_grid(n).tolist()
            grids['equidistributed'][str(n)] = v1['grids']['equidistributed'][str(n)]
            grids['adjoint_weighted'][str(n)] = equidistributed_grid(tm, ag, n).tolist()
        errors = {name: {str(n): {} for n in NS} for name in ('uniform', 'production', 'equidistributed', 'adjoint_weighted')}
        for name in ('uniform', 'production', 'equidistributed'):
            for n in NS:
                for s in TEST_SEEDS:
                    errors[name][str(n)][str(s)] = v1['errors'][name][str(n)][str(s)]
        fields, errs = {}, {}
        for s in TEST_SEEDS:
            ref = torch.load(os.path.join(V1, 'fields', f'ref240_seed{s}.pt')).float().to(DEV)
            noise = make_noise(s)
            for n in NS:
                x = run_from(model, cond, noise, np.array(grids['adjoint_weighted'][str(n)]), 0)[0, 0]
                e = rms(x, ref)
                errors['adjoint_weighted'][str(n)][str(s)] = e
                torch.save(x.half().cpu(), os.path.join(OUT, 'fields', f'adjoint_weighted_N{n}_seed{s}.pt'))
                print(f'adjoint_weighted N={n} seed {s} err {e:.4f}', flush=True)
                if s == 10:
                    fields[f'adjoint_weighted_{n}'], errs[f'adjoint_weighted_{n}'] = x, e
            if s == 10:
                fields['reference'] = ref
                for n in (10, 20):
                    fields[f'production_{n}'] = torch.load(os.path.join(V1, 'fields', f'production_N{n}_seed10.pt')).float().to(DEV)
                    errs[f'production_{n}'] = errors['production'][str(n)]['10']
        summary.update(grids=grids, errors=errors, a_t=tm.tolist(), g_t=g_t.tolist(), elapsed_s=time.time() - t_start)
        with open(os.path.join(OUT, 'summary.json'), 'w') as f:
            json.dump(summary, f)
        plot_profiles(tm, a, gt, g_t, ag, grids)
        plot_errors(errors)
        render_rooms(fields, errs)
    print('done', flush=True)


if __name__ == '__main__':
    main()
