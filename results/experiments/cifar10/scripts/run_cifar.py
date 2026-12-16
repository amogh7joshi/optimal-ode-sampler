"""Optimal-control sampler vs Euler / AB2 on the torchcfm OT-CFM CIFAR-10 model: MSE to dopri5 reference and FID (10k)."""
import json
import os
import time
from dataclasses import dataclass

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch_fidelity
import tyro
from torch.utils.checkpoint import checkpoint
from torchvision.utils import make_grid

from cifar_common import DEV, ROOT, load_model, make_noise, multistep, reference, to_uint8, uniform_controls

NS = (5, 10, 20)
SAMPLERS = ('euler', 'ab2_variable', 'ab2_half', 'optimal')


@dataclass
class Args:
    iters: int = 300
    lr_h: float = 0.05
    lr_c: float = 0.02
    mb: int = 64
    design_budget_s: float = 300.0
    n_fid: int = 10000
    n_test: int = 1024
    batch: int = 500


class ImageSet(torch.utils.data.Dataset):
    def __init__(self, imgs):
        self.imgs = imgs

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.imgs[i]


def fid_of(imgs, cache_root):
    m = torch_fidelity.calculate_metrics(input1=ImageSet(imgs), input2='cifar10-train', fid=True, cuda=True, cache_root=cache_root,
                                         verbose=False, batch_size=500)
    return float(m['frechet_inception_distance'])


def ab2_variable_controls(h):
    """c_k = h_k / (2 h_{k-1}); identical to c=1/2 on a uniform grid."""
    c = np.zeros_like(h)
    c[1:] = h[1:] / (2.0 * h[:-1])
    return c


def step_fn(net, x, v_prev, h, c, t):
    v = net(t.expand(x.shape[0]), x)
    return x + h * ((1.0 + c) * v - c * v_prev), v


def rollout_grad(net, x, w, c_free):
    h = torch.softmax(w, 0)
    c = torch.cat([torch.zeros(1, device=w.device), c_free])
    t = torch.cat([torch.zeros(1, device=w.device), torch.cumsum(h, 0)[:-1]])
    v_prev = torch.zeros_like(x)
    for k in range(len(h)):
        x, v_prev = checkpoint(step_fn, net, x, v_prev, h[k], c[k], t[k], use_reentrant=False)
    return x


def design(net, n, noise, ref, args):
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
        loss = (rollout_grad(net, noise[idx], w, c_free) - ref[idx]).pow(2).mean()
        loss.backward()
        opt.step()
        log.append(float(loss))
        if (it + 1) % 25 == 0 or it == args.iters - 1:
            full = eval_design(net, noise, ref, w.detach(), c_free.detach())
            log[-1] = (float(loss), full)
            print(f'N={n} it={it + 1} mb_loss={float(loss):.5f} full_design_mse={full:.5f} {time.time() - t0:.0f}s', flush=True)
            if full < best[0]:
                best = (full, w.detach().clone(), c_free.detach().clone())
        if time.time() - t0 > args.design_budget_s:
            print(f'N={n} stopped on time budget after {it + 1} iterations', flush=True)
            full = eval_design(net, noise, ref, w.detach(), c_free.detach())
            if full < best[0]:
                best = (full, w.detach().clone(), c_free.detach().clone())
            break
    h = torch.softmax(best[1], 0).cpu().numpy().astype(np.float64)
    c = np.concatenate([[0.0], best[2].cpu().numpy()]).astype(np.float64)
    return h, c, best[0], log, time.time() - t0, it + 1


@torch.no_grad()
def eval_design(net, noise, ref, w, c_free):
    h = torch.softmax(w, 0)
    c = torch.cat([torch.zeros(1, device=w.device), c_free])
    tot = 0.0
    for i in range(0, len(noise), 128):
        tot += (multistep(net, noise[i:i + 128], h, c) - ref[i:i + 128]).pow(2).mean().item() * len(noise[i:i + 128])
    return tot / len(noise)


@torch.no_grad()
def sample(net, noise, h, c, batch):
    return torch.cat([multistep(net, noise[i:i + batch], h, c) for i in range(0, len(noise), batch)])


@torch.no_grad()
def make_reference(net, noise, batch):
    return torch.cat([reference(net, noise[i:i + batch]) for i in range(0, len(noise), batch)])


def save_json(summary):
    with open(os.path.join(ROOT, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)


def plot_curves(summary):
    for key, ylabel, fname in (('fid', 'FID (10k vs CIFAR-10 train)', 'fid_vs_N.png'), ('mse', 'per-sample MSE to fine solution', 'mse_vs_N.png')):
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for s in SAMPLERS:
            ys = [summary['results'].get(f'{s}_N{n}', {}).get(key, np.nan) for n in NS]
            ax.plot(NS, ys, 'o-', label=s)
        if key == 'fid':
            ax.axhline(summary['fid_reference'], color='k', ls='--', label='fine reference (dopri5)')
        else:
            ax.set_yscale('log')
        ax.set_xscale('log')
        ax.set_xticks(NS, [str(n) for n in NS])
        ax.set_xlabel('model calls N')
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, 'panels', fname), dpi=140)
        plt.close(fig)
    fig, axs = plt.subplots(len(NS), 2, figsize=(10, 3 * len(NS)))
    for r, n in enumerate(NS):
        res = summary['results'].get(f'optimal_N{n}')
        if res is None:
            continue
        pos = np.concatenate([[0.0], np.cumsum(res['h'])])
        axs[r, 0].plot(np.linspace(0, 1, n + 1), np.zeros(n + 1), '|', ms=18, color='tab:blue', label='uniform')
        axs[r, 0].plot(pos, np.ones(n + 1), '|', ms=18, color='tab:purple', label='optimal control')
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
    fig.savefig(os.path.join(ROOT, 'panels', 'controls.png'), dpi=120)
    plt.close(fig)


def plot_samples(ref_img, imgs, n):
    rows = [('reference', ref_img)] + [(s, imgs[f'{s}_N{n}']) for s in ('euler', 'ab2_variable', 'optimal')]
    fig, axs = plt.subplots(len(rows), 1, figsize=(8, 1.2 * len(rows) + 0.5))
    for ax, (name, im) in zip(axs, rows):
        ax.imshow(make_grid(im[:8].float() / 255, nrow=8, padding=1).permute(1, 2, 0).numpy())
        ax.set_ylabel(name, rotation=0, ha='right', va='center', fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f'N={n}, same noise')
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, 'panels', f'samples_N{n}.png'), dpi=140)
    plt.close(fig)


def main(args: Args):
    t_start = time.time()
    os.makedirs(os.path.join(ROOT, 'panels'), exist_ok=True)
    cache = None
    net = load_model()
    summary = dict(reference_method='torchdiffeq dopri5 rtol=atol=1e-5 fp32', checkpoint='otcfm_cifar10_weights_step_400000.pt (ema_model)',
                   args=vars(args), results={}, timings={})
    d_noise = make_noise(0, 256).to(DEV)
    f_noise = make_noise(2, args.n_fid).to(DEV)
    t0 = time.time()
    d_ref = make_reference(net, d_noise, args.batch)
    f_ref = make_reference(net, f_noise, args.batch)
    summary['timings']['reference_s'] = time.time() - t0
    print(f'references done {time.time() - t0:.0f}s', flush=True)
    ref_u8 = to_uint8(f_ref).cpu()
    summary['fid_reference'] = fid_of(ref_u8, cache)
    print(f'FID reference {summary["fid_reference"]:.3f}', flush=True)
    save_json(summary)
    imgs = {}
    for n in NS:
        controls = {}
        u_h, u_c0 = uniform_controls(n, 0.0)
        controls['euler'] = (u_h, u_c0)
        controls['ab2_variable'] = (u_h, ab2_variable_controls(u_h))
        controls['ab2_half'] = uniform_controls(n, 0.5)
        h, c, dmse, log, dsec, its = design(net, n, d_noise, d_ref, args)
        controls['optimal'] = (h, c)
        summary['timings'][f'design_N{n}_s'] = dsec
        for s in SAMPLERS:
            hh, cc = controls[s]
            t0 = time.time()
            out = sample(net, f_noise, torch.tensor(hh, dtype=torch.float32, device=DEV), torch.tensor(cc, dtype=torch.float32, device=DEV), args.batch)
            sec = time.time() - t0
            mse = (out[:args.n_test] - f_ref[:args.n_test]).pow(2).flatten(1).mean(1)
            u8 = to_uint8(out).cpu()
            imgs[f'{s}_N{n}'] = u8
            res = dict(h=hh.tolist(), c=cc.tolist(), mse=float(mse.mean()), mse_std=float(mse.std()), fid=fid_of(u8, cache), sample_s=sec)
            if s == 'optimal':
                res.update(design_mse=dmse, design_iters=its, design_log=log)
            summary['results'][f'{s}_N{n}'] = res
            print(f'N={n} {s}: mse {res["mse"]:.5f} fid {res["fid"]:.2f}', flush=True)
            save_json(summary)
        plot_curves(summary)
        if n in (5, 10):
            plot_samples(ref_u8, imgs, n)
    summary['timings']['total_s'] = time.time() - t_start
    save_json(summary)
    plot_curves(summary)
    print('done', flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
