"""Euler error profile a(t) on the ScanNet++ coarse generator, equidistributed step grids, and grid comparison against 240-step references."""
import json
import os
import sys
import time
from dataclasses import dataclass

sys.path.append('.')
sys.path.append('results/debug_visualizations/oc_steer/scripts')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import tyro

from oc_steer import DEV, RUN_DIR, ISO, raycast
from render_views import crop_ceiling
from src.inference.scene_pipeline import ScenePipeline, _build_dataset_conditioning

SHAPE = (1, 1, 128, 64, 128)
NS = (10, 20, 30)
GRIDS = ('uniform', 'production', 'equidistributed')
REF_STEPS = 240
WALL_BUDGET_S = 50 * 60


@dataclass
class Args:
    out_dir: str = 'results/debug_visualizations/oc_sampler/schedule_v1'
    smoke: bool = False


def production_grid(n):
    s = np.linspace(1, 0, n + 1)
    return 10 * s / (1 + 9 * s)


def velocity(model, cond, x, t):
    t_tensor = torch.full((x.shape[0],), 1000 * t, device=x.device, dtype=torch.float32)
    with torch.no_grad():
        return model(x, t_tensor, cond=cond, coarse_geometry=None).float()


def run(model, cond, noise, grid, store=False):
    """Euler on a decreasing grid; returns final x and optionally the list of velocities."""
    x = noise
    vs = []
    for k in range(len(grid) - 1):
        v = velocity(model, cond, x, float(grid[k]))
        x = x - float(grid[k] - grid[k + 1]) * v
        if store:
            vs.append(v)
    return x, vs


def make_noise(seed):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randn(SHAPE, device=DEV, generator=gen)


def profile_from(vs, grid):
    """Returns midpoint times and RMS over voxels of dv/dt between consecutive steps."""
    a, tm = [], []
    for k in range(len(vs) - 1):
        dt = float(grid[k] - grid[k + 1])
        a.append(((vs[k + 1] - vs[k]) / dt).pow(2).mean().sqrt().item())
        tm.append(0.5 * float(grid[k] + grid[k + 1]))
    return np.array(tm), np.array(a)


def smooth_floor(a):
    la = np.log(np.maximum(a, 1e-30))
    pad = np.pad(la, 2, mode='edge')
    sm = np.exp(np.convolve(pad, np.ones(5) / 5, mode='valid'))
    return np.maximum(sm, 1e-6 * sm.max())


def equidistributed_grid(tm, a, n):
    tf = np.linspace(0, 1, 20001)
    rho = np.sqrt(np.interp(tf, tm[::-1], a[::-1]))
    seg = 0.5 * (rho[1:] + rho[:-1]) * np.diff(tf)
    cum_from_zero = np.concatenate([[0.0], np.cumsum(seg)])
    r = cum_from_zero[-1] - cum_from_zero
    targets = np.arange(n + 1) / n * r[0]
    grid = np.interp(targets, r[::-1], tf[::-1])
    grid[0], grid[-1] = 1.0, 0.0
    return grid


def rms(a, b):
    return (a - b).pow(2).mean().sqrt().item()


def save_field(out, name, x):
    torch.save(x[0, 0].half().cpu(), os.path.join(out, 'fields', f'{name}.pt'))


def plot_profile(out, tm, a, grids):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(tm, a, color='k')
    ax.set_yscale('log')
    ax.set_xlim(1, 0)
    ax.set_xlabel('t (1 = noise, 0 = data)')
    ax.set_ylabel('a(t) = RMS ||x\'\'(t)||')
    lo, hi = a.min(), a.max()
    for row, (name, color) in enumerate((('production', 'tab:blue'), ('equidistributed', 'tab:red'))):
        g = np.array(grids[name]['20'])
        y = lo * (hi / lo) ** (-0.04 - 0.06 * row)
        ax.plot(g, np.full_like(g, y), '|', color=color, markersize=12, markeredgewidth=1.5)
        ax.text(0.99, y * 1.15, f'N=20 {name}', color=color, fontsize=9, ha='left', va='bottom')
    ax.set_ylim(lo * (hi / lo) ** -0.18, hi * 1.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'panels', 'profile.png'), dpi=140)
    plt.close(fig)


def plot_error(out, errors):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for name, color in zip(GRIDS, ('tab:gray', 'tab:blue', 'tab:red')):
        ns = [n for n in NS if str(n) in errors[name]]
        per = np.array([[errors[name][str(n)][s] for s in errors[name][str(n)]] for n in ns])
        ax.plot(ns, per.mean(1), '-', color=color, label=name)
        for j in range(per.shape[1]):
            ax.plot(ns, per[:, j], 'o', color=color, markersize=4)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('N (Euler steps)')
    ax.set_ylabel('RMS error vs 240-step reference')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'panels', 'error_vs_N.png'), dpi=140)
    plt.close(fig)


def render_rooms(out, fields, errs):
    cols = [('reference', 'reference (240)'), ('production_10', 'production N=10'), ('equidistributed_10', 'equidistributed N=10'),
            ('uniform_10', 'uniform N=10'), ('production_20', 'production N=20'), ('equidistributed_20', 'equidistributed N=20')]
    cols = [c for c in cols if c[0] in fields]
    imgs = {}
    for name, _ in cols:
        fld = crop_ceiling(fields[name][0, 0].float().to(DEV), 2.0)
        imgs[name] = raycast(fld, size=384, extent=92.0, elev=50.0, azim=45.0, iso=ISO)
    fig, axs = plt.subplots(1, len(cols), figsize=(3.4 * len(cols), 3.8), squeeze=False, facecolor='white')
    for j, (name, title) in enumerate(cols):
        title = f'{title}\nRMS {errs[name]:.4f}' if name in errs else title
        plt.imsave(os.path.join(out, 'renders', f'seed10_{name}.png'), imgs[name], cmap='gray', vmin=0, vmax=1)
        axs[0, j].imshow(imgs[name], cmap='gray', vmin=0, vmax=1)
        axs[0, j].set_title(title, fontsize=10)
        axs[0, j].axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'panels', 'rooms_seed10.png'), dpi=120)
    plt.close(fig)


def main(args: Args):
    t_start = time.time()
    out = args.out_dir
    ref_steps = 3 if args.smoke else REF_STEPS
    if args.smoke:
        out = os.path.join(out, 'smoke')
    for sub in ('panels', 'renders', 'fields'):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    pipeline = ScenePipeline(torch.device(DEV))
    pipeline.add_level('coarse', RUN_DIR, dataset_type='scannet', autoguidance=True)
    handle = pipeline.levels['coarse']
    model = handle.generator
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dataset_cond = _build_dataset_conditioning(handle, 1, torch.device(DEV))
    cond = {'dataset': dataset_cond} if dataset_cond is not None else None
    summary = dict(precision='fp32 (no autocast)', ref_steps=ref_steps)
    with handle.pipeline.ema_context():
        noise = make_noise(0)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(3):
            run(model, cond, noise, production_grid(1))
        torch.cuda.synchronize()
        spe = (time.time() - t0) / 3
        summary['sec_per_eval'] = spe
        summary['peak_mem_gb'] = torch.cuda.max_memory_allocated() / 2**30
        print(f"sec/eval {spe:.2f} peak mem {summary['peak_mem_gb']:.1f} GB", flush=True)
        if args.smoke:
            with open(os.path.join(out, 'summary.json'), 'w') as f:
                json.dump(summary, f)
            return
        prof_grid = production_grid(ref_steps)
        profs = []
        for seed in (0, 1):
            _, vs = run(model, cond, make_noise(seed), prof_grid, store=True)
            tm, a = profile_from(vs, prof_grid)
            profs.append(a)
            del vs
            print(f'profile seed {seed} done {time.time() - t_start:.0f}s', flush=True)
        a = smooth_floor(np.mean(profs, 0))
        grids = {'uniform': {}, 'production': {}, 'equidistributed': {}}
        for n in NS:
            grids['uniform'][str(n)] = np.linspace(1, 0, n + 1).tolist()
            grids['production'][str(n)] = production_grid(n).tolist()
            grids['equidistributed'][str(n)] = equidistributed_grid(tm, a, n).tolist()
        with open(os.path.join(out, 'grids.json'), 'w') as f:
            json.dump(grids, f)
        plot_profile(out, tm, a, grids)
        summary.update(a_t=tm.tolist(), a_values=a.tolist(), grids=grids)
        errors = {g: {str(n): {} for n in NS} for g in GRIDS}
        summary['errors'] = errors
        room_fields, room_errs = {}, {}
        for seed in (10, 11):
            noise = make_noise(seed)
            ref, _ = run(model, cond, noise, prof_grid)
            save_field(out, f'ref240_seed{seed}', ref)
            if seed == 10:
                room_fields['reference'] = ref.cpu()
                ref240_seed10 = ref
            for n in NS:
                for g in GRIDS:
                    x, _ = run(model, cond, noise, np.array(grids[g][str(n)]))
                    errors[g][str(n)][str(seed)] = rms(x, ref)
                    save_field(out, f'{g}_N{n}_seed{seed}', x)
                    if seed == 10 and n in (10, 20):
                        room_fields[f'{g}_{n}'] = x.cpu()
                        room_errs[f'{g}_{n}'] = errors[g][str(n)][str(seed)]
            with open(os.path.join(out, 'summary.json'), 'w') as f:
                json.dump(summary, f)
            print(f'test seed {seed} done {time.time() - t_start:.0f}s', flush=True)
        plot_error(out, errors)
        render_rooms(out, room_fields, room_errs)
        if time.time() - t_start + 2 * REF_STEPS * spe < WALL_BUDGET_S:
            ref480, _ = run(model, cond, make_noise(10), production_grid(2 * REF_STEPS))
            summary['reference_check_rms_240_vs_480_seed10'] = rms(ref240_seed10, ref480)
        else:
            summary['reference_check_rms_240_vs_480_seed10'] = 'skipped (time budget)'
    summary['elapsed_s'] = time.time() - t_start
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(summary, f)


if __name__ == '__main__':
    main(tyro.cli(Args))
