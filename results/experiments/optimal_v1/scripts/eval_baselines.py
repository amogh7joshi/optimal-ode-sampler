"""Held-out comparison at equal model calls: Euler, Adams-Bashforth 2 (variable-step and constant 1/2) on the production grid, and the optimal-control sampler."""
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import List

sys.path.append('.')
sys.path.append('results/debug_visualizations/oc_steer/scripts')
sys.path.append('results/debug_visualizations/oc_sampler/schedule_v1/scripts')
sys.path.append('results/debug_visualizations/oc_sampler/optimal_v1/scripts')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import tyro

from oc_steer import DEV, ISO, RUN_DIR, raycast
from optimal_sampler import fine_reference, rollout_eval
from render_views import crop_ceiling
from schedule_test import make_noise, production_grid, rms
from src.inference.scene_pipeline import ScenePipeline, _build_dataset_conditioning

V1 = 'results/debug_visualizations/oc_sampler/schedule_v1'
OUT = 'results/debug_visualizations/oc_sampler/optimal_v1/baselines'
REF_STEPS = 240
NS = (10, 20)
METHODS = ('euler', 'ab2_variable', 'ab2_half', 'optimal_control')


@dataclass
class Args:
    seeds: List[int] = field(default_factory=lambda: [10, 11, 12, 13])
    render_seed: int = -1


def method_controls(name, n):
    grid = production_grid(n)
    h = grid[:-1] - grid[1:]
    if name == 'euler':
        return h, np.zeros(n)
    if name == 'ab2_variable':
        return h, np.concatenate([[0.0], h[1:] / (2.0 * h[:-1])])
    if name == 'ab2_half':
        return h, np.concatenate([[0.0], np.full(n - 1, 0.5)])
    s = json.load(open(f'results/debug_visualizations/oc_sampler/optimal_v1/summary_N{n}.json'))
    return np.array(s['h_optimal']), np.array(s['c_optimal'])


def reference(model, cond, seed):
    path = os.path.join(V1, 'fields', f'ref240_seed{seed}.pt')
    if os.path.exists(path):
        return torch.load(path).float().to(DEV)
    x = fine_reference(model, cond, seed, REF_STEPS)[0, 0]
    torch.save(x.half().cpu(), os.path.join(OUT, 'fields', f'ref240_seed{seed}.pt'))
    return x


def render_row(fields, errs, seed, n):
    cols = [('reference', 'reference (240)')] + [(m, m.replace('_', ' ')) for m in METHODS]
    fig, axs = plt.subplots(1, len(cols), figsize=(3.4 * len(cols), 3.9), squeeze=False, facecolor='white')
    for j, (name, title) in enumerate(cols):
        img = raycast(crop_ceiling(fields[name].float().to(DEV), 2.0), size=384, extent=92.0, elev=50.0, azim=45.0, iso=ISO)
        plt.imsave(os.path.join(OUT, 'renders', f'N{n}_seed{seed}_{name}.png'), img, cmap='gray', vmin=0, vmax=1)
        axs[0, j].imshow(img, cmap='gray', vmin=0, vmax=1)
        axs[0, j].set_title(f'{title}, N={n}\nRMS {errs[name]:.4f}' if name in errs else title, fontsize=10)
        axs[0, j].axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'panels', f'rooms_N{n}_seed{seed}.png'), dpi=120)
    plt.close(fig)


def main(args: Args):
    t_start = time.time()
    for sub in ('panels', 'renders', 'fields'):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    pipeline = ScenePipeline(torch.device(DEV))
    pipeline.add_level('coarse', RUN_DIR, dataset_type='scannet', autoguidance=True)
    handle = pipeline.levels['coarse']
    model = handle.generator
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dataset_cond = _build_dataset_conditioning(handle, 1, torch.device(DEV))
    cond = {'dataset': dataset_cond} if dataset_cond is not None else None
    errors = {m: {str(n): {} for n in NS} for m in METHODS}
    with handle.pipeline.ema_context():
        for seed in args.seeds:
            ref = reference(model, cond, seed)
            noise = make_noise(seed)
            for n in NS:
                fields, errs = {'reference': ref}, {}
                for m in METHODS:
                    h, c = method_controls(m, n)
                    x = rollout_eval(model, cond, noise, h, c)[0, 0]
                    errs[m] = rms(x, ref)
                    errors[m][str(n)][str(seed)] = errs[m]
                    fields[m] = x
                print(f'seed {seed} N={n} ' + ' '.join(f'{m}={errs[m]:.4f}' for m in METHODS) + f' {time.time() - t_start:.0f}s', flush=True)
                if seed == args.render_seed:
                    render_row(fields, errs, seed, n)
            with open(os.path.join(OUT, f'errors_seeds_{"_".join(map(str, args.seeds))}.json'), 'w') as f:
                json.dump(errors, f)
    print('done', flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
