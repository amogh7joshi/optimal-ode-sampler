"""Open-loop optimal control of an N-step sampler: step sizes h_k (softmax, sum 1) and extrapolation weights c_k, designed against the model's own fine solution on design seeds, evaluated on held-out seeds."""
import json
import os
import sys
import time
from dataclasses import dataclass

sys.path.append('.')
sys.path.append('results/debug_visualizations/oc_steer/scripts')
sys.path.append('results/debug_visualizations/oc_sampler/schedule_v1/scripts')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import tyro
from torch.utils.checkpoint import checkpoint

from oc_steer import DEV, ISO, RUN_DIR, raycast
from render_views import crop_ceiling
from schedule_test import make_noise, production_grid, rms, velocity
from src.inference.scene_pipeline import ScenePipeline, _build_dataset_conditioning

V1 = 'results/debug_visualizations/oc_sampler/schedule_v1'
OUT_ROOT = 'results/debug_visualizations/oc_sampler/optimal_v1'
DESIGN_SEEDS = (0, 1, 2, 3)
TEST_SEEDS = (10, 11)
DESIGN_REF_STEPS = 120


@dataclass
class Args:
    n: int = 10
    iters: int = 60
    lr_h: float = 0.05
    lr_c: float = 0.02
    budget_s: float = 2700.0


def model_velocity(model, cond, x, t):
    """Differentiable in x and in the scalar time tensor t."""
    return model(x, (1000.0 * t).reshape(1), cond=cond, coarse_geometry=None).float()


def sampler_step(x, v_prev, h, c, t, model, cond):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        v = model_velocity(model, cond, x, t)
    x_new = x - h * ((1.0 + c) * v - c * v_prev)
    return x_new, v


def controls(w, c_free):
    h = torch.softmax(w, 0)
    c = torch.cat([torch.zeros(1, device=w.device), c_free])
    t = 1.0 - torch.cat([torch.zeros(1, device=w.device), torch.cumsum(h, 0)[:-1]])
    return h, c, t


def rollout_grad(model, cond, noise, w, c_free):
    h, c, t = controls(w, c_free)
    x = noise
    v_prev = torch.zeros_like(noise)
    for k in range(len(h)):
        x, v_prev = checkpoint(sampler_step, x, v_prev, h[k], c[k], t[k], model, cond, use_reentrant=False)
    return x


def rollout_eval(model, cond, noise, h, c):
    """fp32, no grad, same discrete dynamics."""
    t = 1.0 - np.concatenate([[0.0], np.cumsum(h)[:-1]])
    x = noise
    v_prev = torch.zeros_like(noise)
    for k in range(len(h)):
        v = velocity(model, cond, x, float(t[k]))
        x = x - float(h[k]) * ((1.0 + float(c[k])) * v - float(c[k]) * v_prev)
        v_prev = v
    return x


def fine_reference(model, cond, seed, steps):
    grid = production_grid(steps)
    x = make_noise(seed)
    for k in range(steps):
        x = x - float(grid[k] - grid[k + 1]) * velocity(model, cond, x, float(grid[k]))
    return x


def plot_controls(out, n, h0, h, c, log):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    t0 = 1.0 - np.concatenate([[0.0], np.cumsum(h0)])
    t1 = 1.0 - np.concatenate([[0.0], np.cumsum(h)])
    axs[0].plot(t0, np.zeros_like(t0), '|', color='tab:blue', markersize=18, markeredgewidth=1.5)
    axs[0].plot(t1, np.ones_like(t1), '|', color='tab:purple', markersize=18, markeredgewidth=1.5)
    axs[0].set_yticks([0, 1], ['production', 'optimal control'])
    axs[0].set_xlim(1, 0)
    axs[0].set_ylim(-0.7, 1.7)
    axs[0].set_xlabel(f't, N = {n} step positions')
    axs[1].bar(np.arange(n), c, color='tab:purple')
    axs[1].axhline(0, color='k', lw=0.8)
    axs[1].set_xlabel('step k')
    axs[1].set_ylabel('extrapolation weight c_k')
    its = [e['iter'] for e in log]
    axs[2].plot(its, [e['design_rms'] for e in log], 'k-')
    axs[2].set_xlabel('iteration')
    axs[2].set_ylabel('design RMS error (bf16 rollouts)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'panels', f'controls_N{n}.png'), dpi=140)
    plt.close(fig)


def render_rooms(out, n, fields, errs):
    cols = [('reference', 'reference (240)'), ('production', f'production N={n}'), ('optimal', f'optimal control N={n}')]
    fig, axs = plt.subplots(1, len(cols), figsize=(3.6 * len(cols), 3.9), squeeze=False, facecolor='white')
    for j, (name, title) in enumerate(cols):
        img = raycast(crop_ceiling(fields[name].float().to(DEV), 2.0), size=384, extent=92.0, elev=50.0, azim=45.0, iso=ISO)
        plt.imsave(os.path.join(out, 'renders', f'N{n}_seed10_{name}.png'), img, cmap='gray', vmin=0, vmax=1)
        axs[0, j].imshow(img, cmap='gray', vmin=0, vmax=1)
        axs[0, j].set_title(f'{title}\nRMS {errs[name]:.4f}' if name in errs else title, fontsize=10)
        axs[0, j].axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'panels', f'rooms_N{n}_seed10.png'), dpi=120)
    plt.close(fig)


def main(args: Args):
    t_start = time.time()
    out = OUT_ROOT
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
    n = args.n
    grid0 = production_grid(n)
    h0 = grid0[:-1] - grid0[1:]
    w = torch.tensor(np.log(h0), dtype=torch.float32, device=DEV, requires_grad=True)
    c_free = torch.zeros(n - 1, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([{'params': [w], 'lr': args.lr_h}, {'params': [c_free], 'lr': args.lr_c}])
    log = []
    with handle.pipeline.ema_context():
        refs = {s: fine_reference(model, cond, s, DESIGN_REF_STEPS) for s in DESIGN_SEEDS}
        print(f'design references done {time.time() - t_start:.0f}s', flush=True)
        best = (float('inf'), None, None)
        for it in range(args.iters):
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for s in DESIGN_SEEDS:
                x = rollout_grad(model, cond, make_noise(s), w, c_free)
                loss = (x - refs[s]).pow(2).mean() / len(DESIGN_SEEDS)
                loss.backward()
                total += loss.item()
            design_rms = float(np.sqrt(total))
            if design_rms < best[0]:
                best = (design_rms, w.detach().clone(), c_free.detach().clone())
            opt.step()
            h, c, _ = controls(w.detach(), c_free.detach())
            log.append(dict(iter=it, design_rms=design_rms, sec=time.time() - t0, h=h.tolist(), c=c.tolist()))
            print(f'N={n} it={it} design_rms={design_rms:.4f} {time.time() - t0:.0f}s', flush=True)
            if time.time() - t_start > args.budget_s:
                print(f'stopped on time budget after {it + 1} iterations', flush=True)
                break
        h_opt, c_opt, _ = controls(best[1], best[2])
        h_opt, c_opt = h_opt.cpu().numpy(), c_opt.cpu().numpy()
        errors = {'production': {}, 'optimal': {}}
        fields, errs = {}, {}
        for s in TEST_SEEDS:
            ref = torch.load(os.path.join(V1, 'fields', f'ref240_seed{s}.pt')).float().to(DEV)
            noise = make_noise(s)
            x_prod = rollout_eval(model, cond, noise, h0, np.zeros(n))[0, 0]
            x_opt = rollout_eval(model, cond, noise, h_opt, c_opt)[0, 0]
            errors['production'][str(s)] = rms(x_prod, ref)
            errors['optimal'][str(s)] = rms(x_opt, ref)
            torch.save(x_opt.half().cpu(), os.path.join(out, 'fields', f'optimal_N{n}_seed{s}.pt'))
            print(f'test seed {s}: production {errors["production"][str(s)]:.4f} optimal {errors["optimal"][str(s)]:.4f}', flush=True)
            if s == 10:
                fields.update(reference=ref, production=x_prod, optimal=x_opt)
                errs.update(production=errors['production']['10'], optimal=errors['optimal']['10'])
    summary = dict(n=n, design_seeds=DESIGN_SEEDS, test_seeds=TEST_SEEDS, design_ref_steps=DESIGN_REF_STEPS,
                   design_precision='bf16 autocast (gradients)', eval_precision='fp32', h_production=h0.tolist(),
                   h_optimal=h_opt.tolist(), c_optimal=c_opt.tolist(), best_design_rms=best[0], errors=errors, log=log,
                   elapsed_s=time.time() - t_start)
    with open(os.path.join(out, f'summary_N{n}.json'), 'w') as f:
        json.dump(summary, f)
    plot_controls(out, n, h0, h_opt, c_opt, log)
    render_rooms(out, n, fields, errs)
    print('done', flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
