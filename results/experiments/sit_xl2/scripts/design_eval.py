"""Design (w, c) per N against the dopri5 references, held-out latent MSE for euler / ab2 / optimal, sample panels, control plots."""
import json
import os
import time
from dataclasses import dataclass

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import tyro
from PIL import Image, ImageDraw
from torch.utils.checkpoint import checkpoint

from sit_common import DEV, PANEL_CLASSES, ROOT, decode, load_model, load_vae, multistep, sample, uniform_controls, velocity


NS = (5, 10, 20)
SAMPLERS = ('euler', 'ab2', 'optimal')


@dataclass
class Args:
    iters: int = 300
    lr_h: float = 0.05
    lr_c: float = 0.02
    mb: int = 32
    design_budget_s: float = 600.0
    batch: int = 125


def step_fn(net, x, y, v_prev, h, c, t):
    v = velocity(net, x, t, y)
    return x + h * ((1.0 + c) * v - c * v_prev), v


def rollout_grad(net, x, y, w, c_free):
    h = torch.softmax(w, 0)
    c = torch.cat([torch.zeros(1, device=w.device), c_free])
    t = torch.cat([torch.zeros(1, device=w.device), torch.cumsum(h, 0)[:-1]])
    v_prev = torch.zeros_like(x)
    for k in range(len(h)):
        x, v_prev = checkpoint(step_fn, net, x, y, v_prev, h[k], c[k], t[k], use_reentrant=False)
    return x


@torch.no_grad()
def eval_design(net, noise, y, ref, w, c_free):
    h = torch.softmax(w, 0)
    c = torch.cat([torch.zeros(1, device=w.device), c_free])
    tot = 0.0
    for i in range(0, len(noise), 128):
        sl = slice(i, i + 128)
        tot += (multistep(net, noise[sl].to(DEV), y[sl].to(DEV), h, c) - ref[sl].to(DEV)).pow(2).mean().item() * len(noise[sl])
    return tot / len(noise)


def design(net, n, d, args):
    noise, y, ref = d['noise'].to(DEV), d['y'].to(DEV), d['ref'].to(DEV)
    w = torch.full((n,), float(np.log(1.0 / n)), device=DEV, requires_grad=True)
    c_free = torch.zeros(n - 1, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([{'params': [w], 'lr': args.lr_h}, {'params': [c_free], 'lr': args.lr_c}])
    gen = torch.Generator().manual_seed(123)
    best = (float('inf'), w.detach().clone(), c_free.detach().clone())
    log = []
    t0 = time.time()
    for it in range(args.iters):
        idx = torch.randperm(len(noise), generator=gen)[:args.mb].to(DEV)
        opt.zero_grad(set_to_none=True)
        loss = (rollout_grad(net, noise[idx], y[idx], w, c_free) - ref[idx]).pow(2).mean()
        loss.backward()
        opt.step()
        out_of_time = time.time() - t0 > args.design_budget_s
        if (it + 1) % 10 == 0 or it == args.iters - 1 or out_of_time:
            full = eval_design(net, noise, y, ref, w.detach(), c_free.detach())
            log.append((it + 1, float(loss), full))
            print(f'N={n} it={it + 1} mb_loss={float(loss):.5f} full_design_mse={full:.5f} {time.time() - t0:.0f}s', flush=True)
            if full < best[0]:
                best = (full, w.detach().clone(), c_free.detach().clone())
        if out_of_time:
            print(f'N={n} stopped on time budget after {it + 1} iterations', flush=True)
            break
    h = torch.softmax(best[1], 0).cpu().numpy().astype(np.float64)
    c = np.concatenate([[0.0], best[2].cpu().numpy()]).astype(np.float64)
    return h, c, best[0], log, time.time() - t0, it + 1


def save_tiles(imgs, name_row, n):
    os.makedirs(f'{ROOT}/renders/N{n}', exist_ok=True)
    for cls, im in zip(PANEL_CLASSES, imgs):
        Image.fromarray(im.permute(1, 2, 0).numpy()).save(f'{ROOT}/renders/N{n}/{name_row}_c{cls}.png')


def sample_panel(rows, n):
    label_w, head_h = 130, 22
    canvas = Image.new('RGB', (label_w + 256 * len(PANEL_CLASSES), head_h + 256 * len(rows)), 'white')
    draw = ImageDraw.Draw(canvas)
    for j, cls in enumerate(PANEL_CLASSES):
        draw.text((label_w + 256 * j + 4, 4), f'class {cls}', fill='black')
    for i, (name, imgs) in enumerate(rows):
        draw.text((4, head_h + 256 * i + 120), name, fill='black')
        for j, im in enumerate(imgs):
            canvas.paste(Image.fromarray(im.permute(1, 2, 0).numpy()), (label_w + 256 * j, head_h + 256 * i))
    canvas.save(f'{ROOT}/panels/samples_N{n}.png')


def plot_design(summary):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for s in SAMPLERS:
        ax.plot(NS, [summary['results'][f'{s}_N{n}']['mse'] for n in NS], 'o-', label=s)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks(NS, [str(n) for n in NS])
    ax.set_xlabel('steps N (2 network evals each, CFG)')
    ax.set_ylabel('held-out latent MSE to dopri5')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{ROOT}/panels/mse_vs_N.png', dpi=140)
    plt.close(fig)
    fig, axs = plt.subplots(len(NS), 2, figsize=(10, 3 * len(NS)))
    for r, n in enumerate(NS):
        res = summary['results'][f'optimal_N{n}']
        axs[r, 0].plot(np.linspace(0, 1, n + 1), np.zeros(n + 1), '|', ms=18, color='tab:blue', label='uniform')
        axs[r, 0].plot(np.concatenate([[0.0], np.cumsum(res['h'])]), np.ones(n + 1), '|', ms=18, color='tab:purple', label='optimal control')
        axs[r, 0].set_ylim(-0.7, 1.7)
        axs[r, 0].set_yticks([])
        axs[r, 0].set_ylabel(f'N={n}')
        axs[r, 0].set_xlabel('t (0 noise, 1 data)')
        axs[r, 1].bar(np.arange(n), res['c'], color='tab:purple')
        axs[r, 1].axhline(0.5, color='tab:blue', ls=':')
        axs[r, 1].set_xlabel('step k')
        axs[r, 1].set_ylabel('c_k')
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{ROOT}/panels/controls.png', dpi=120)
    plt.close(fig)


def main(args: Args):
    os.makedirs(f'{ROOT}/panels', exist_ok=True)
    refs = torch.load(f'{ROOT}/refs.pt')
    net = load_model()
    vae = load_vae()
    summary = dict(args=vars(args), cfg_scale=1.5, precision='fp32 with TF32 matmul', reference=f'torchdiffeq dopri5 rtol=atol={refs["tol"]}',
                   ref_nfe={k: refs[k]['nfe'] for k in ('design', 'test', 'panel')}, results={})
    test, panel = refs['test'], refs['panel']
    ref_img = decode(vae, panel['ref'])
    save_tiles(ref_img, 'reference', 0)
    for n in NS:
        h, c, dmse, log, dsec, its = design(net, n, refs['design'], args)
        controls = dict(euler=uniform_controls(n, 0.0), ab2=uniform_controls(n, 0.5), optimal=(h, c))
        rows = [('fine reference', ref_img)]
        for s in SAMPLERS:
            hh, cc = controls[s]
            out = sample(net, test['noise'], test['y'], hh, cc, args.batch)
            mse = (out - test['ref']).pow(2).flatten(1).mean(1)
            res = dict(h=hh.tolist(), c=cc.tolist(), mse=float(mse.mean()), mse_std=float(mse.std()), n_test=len(mse))
            if s == 'optimal':
                res.update(design_mse=dmse, design_iters=its, design_s=dsec, design_log=log)
            summary['results'][f'{s}_N{n}'] = res
            print(f'N={n} {s}: held-out mse {res["mse"]:.5f}', flush=True)
            if n in (5, 10):
                imgs = decode(vae, sample(net, panel['noise'], panel['y'], hh, cc, 8))
                save_tiles(imgs, s, n)
                rows.append((s if s != 'optimal' else 'optimal control', imgs))
        if n in (5, 10):
            sample_panel(rows, n)
        with open(f'{ROOT}/summary_design.json', 'w') as f:
            json.dump(summary, f, indent=1)
    with open(f'{ROOT}/controls.json', 'w') as f:
        json.dump({k: dict(h=v['h'], c=v['c']) for k, v in summary['results'].items()}, f)
    plot_design(summary)
    print('done', flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
