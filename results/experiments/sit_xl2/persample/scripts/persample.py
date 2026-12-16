"""Per-sample 10-step schedules on SiT-XL/2: ORACLE (MSE to exact solution) vs ENERGY (PMP terminal costate = model score at t*)."""
import json
import os
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'scripts'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import tyro
from PIL import Image
from torch.utils.checkpoint import checkpoint

from sit_common import CFG, DEV, NULL, ROOT, decode, load_model, load_vae, uniform_controls

OUT = f'{ROOT}/persample'
N = 10
T_STAR = 0.95


@dataclass
class Args:
    n_samples: int = 64
    iters: int = 150
    lr_h: float = 0.05
    lr_c: float = 0.02
    out: str = OUT


def velocity_vec(net, x, t_vec, y):
    """Guided velocity with per-sample times (t=0 noise, t=1 data)."""
    b = x.shape[0]
    xx = torch.cat([x, x])
    yy = torch.cat([y, torch.full_like(y, NULL)])
    return net.forward_with_cfg(xx, torch.cat([t_vec, t_vec]), yy, CFG)[:b]


def step_fn(net, x, y, v_prev, h, c, t):
    v = velocity_vec(net, x, t, y)
    return x + h[:, None, None, None] * ((1.0 + c[:, None, None, None]) * v - c[:, None, None, None] * v_prev), v


def schedule(w, c_free):
    h = torch.softmax(w, 1)
    c = torch.cat([torch.zeros_like(c_free[:, :1]), c_free], 1)
    t = torch.cat([torch.zeros_like(h[:, :1]), torch.cumsum(h, 1)[:, :-1]], 1)
    return h, c, t


def rollout(net, x, y, w, c_free, grad):
    h, c, t = schedule(w, c_free)
    v_prev = torch.zeros_like(x)
    for k in range(N):
        if grad:
            x, v_prev = checkpoint(step_fn, net, x, y, v_prev, h[:, k], c[:, k], t[:, k], use_reentrant=False)
        else:
            x, v_prev = step_fn(net, x, y, v_prev, h[:, k], c[:, k], t[:, k])
    return x


@torch.no_grad()
def score(net, x, y):
    t = torch.full((x.shape[0],), T_STAR, device=x.device)
    return (T_STAR * velocity_vec(net, x, t, y) - x) / (1.0 - T_STAR)


def init_params(h0, c0, b):
    w = torch.log(torch.tensor(h0, dtype=torch.float32, device=DEV)).repeat(b, 1).requires_grad_(True)
    c = torch.tensor(c0[1:], dtype=torch.float32, device=DEV).repeat(b, 1).requires_grad_(True)
    return w, c


def optimise(net, noise, y, ref, h0, c0, args, arm):
    b = len(noise)
    w, c_free = init_params(h0, c0, b)
    opt = torch.optim.Adam([{'params': [w], 'lr': args.lr_h}, {'params': [c_free], 'lr': args.lr_c}])
    best_loss = torch.full((b,), float('inf'), device=DEV)
    best_w, best_c = w.detach().clone(), c_free.detach().clone()
    log = []
    t0 = time.time()
    for it in range(args.iters):
        opt.zero_grad(set_to_none=True)
        x = rollout(net, noise, y, w, c_free, True)
        s = score(net, x.detach(), y)
        mse = (x.detach() - ref).pow(2).flatten(1).mean(1)
        if arm == 'oracle':
            (x - ref).pow(2).flatten(1).mean(1).sum().backward()
            better = mse < best_loss
            best_loss = torch.where(better, mse, best_loss)
            best_w[better], best_c[better] = w.detach()[better], c_free.detach()[better]
        else:
            x.backward(gradient=-s)
        log.append((it + 1, float(mse.mean()), float(s.pow(2).flatten(1).mean(1).sqrt().mean())))
        opt.step()
        print(f'{arm} it={it + 1} mse={log[-1][1]:.5f} score_rms={log[-1][2]:.3f} {time.time() - t0:.1f}s', flush=True)
    if arm == 'energy':
        best_w, best_c = w.detach(), c_free.detach()
    else:
        with torch.no_grad():
            x = rollout(net, noise, y, w.detach(), c_free.detach(), False)
            mse = (x - ref).pow(2).flatten(1).mean(1)
            better = mse < best_loss
            best_w[better], best_c[better] = w.detach()[better], c_free.detach()[better]
    return best_w, best_c, log


@torch.no_grad()
def evaluate(net, noise, y, ref, w, c_free):
    x = rollout(net, noise, y, w, c_free, False)
    mse = (x - ref).pow(2).flatten(1).mean(1)
    s = score(net, x, y).pow(2).flatten(1).mean(1).sqrt()
    h, c, t = schedule(w, c_free)
    return x, mse, s, h, c, t


def pc1_scores(logh, shared_logh):
    d = (logh - shared_logh).cpu().numpy()
    d = d - d.mean(0)
    u, s, vt = np.linalg.svd(d, full_matrices=False)
    return d @ vt[0]


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def plot_schedules(res, shared_t, path):
    fig, axs = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, arm in zip(axs, ('oracle', 'energy')):
        t = res[arm]['t'].cpu().numpy()
        for row in t:
            ax.plot(np.arange(N), row, color='tab:blue', alpha=0.15, lw=0.8)
        ax.plot(np.arange(N), shared_t, color='k', lw=2.5, label='shared')
        ax.set_title(arm)
        ax.set_xlabel('step k')
        ax.legend()
    axs[0].set_ylabel('step start position t_k')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_scatter(po, pe, r, path):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.scatter(po, pe, s=14)
    ax.set_xlabel('oracle PC1 score')
    ax.set_ylabel('energy PC1 score')
    ax.set_title(f'r = {r:.2f}')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def images_panel(vae, rows, path, n=8):
    tiles = []
    for z in rows:
        im = decode(vae, z[:n]).permute(0, 2, 3, 1).numpy()
        tiles.append(np.concatenate(list(im), 1))
    Image.fromarray(np.concatenate(tiles, 0)).save(path)


def main(args: Args):
    for d in ('panels', 'scripts', 'logs'):
        os.makedirs(f'{args.out}/{d}', exist_ok=True)
    refs = torch.load(f'{ROOT}/refs.pt', weights_only=False)
    summ = json.load(open(f'{ROOT}/summary.json'))['results']['optimal_N10']
    b = args.n_samples
    noise, y, ref = (refs['test'][k][:b].to(DEV) for k in ('noise', 'y', 'ref'))
    net = load_model()
    h_s, c_s = np.array(summ['h']), np.array(summ['c'])
    h_a, c_a = uniform_controls(N, 0.5)
    ws, cs = init_params(h_s, c_s, b)
    wa, ca = init_params(h_a, c_a, b)
    shared = evaluate(net, noise, y, ref, ws.detach(), cs.detach())
    ab2 = evaluate(net, noise, y, ref, wa.detach(), ca.detach())
    res = {}
    logs = {}
    for arm in ('oracle', 'energy'):
        w, c, logs[arm] = optimise(net, noise, y, ref, h_s, c_s, args, arm)
        x, mse, s, h, cc, t = evaluate(net, noise, y, ref, w, c)
        res[arm] = dict(x=x, mse=mse, score=s, h=h, c=cc, t=t)
    with torch.no_grad():
        t0 = torch.zeros(b, device=DEV)
        xx, yy = torch.cat([noise, noise]), torch.cat([y, torch.full_like(y, NULL)])
        out = net(xx, torch.cat([t0, t0]), yy)[:, :4]
        gap = (out[:b] - out[b:]).flatten(1).norm(dim=1).cpu().numpy()
        u0 = velocity_vec(net, noise, t0, y).flatten(1).norm(dim=1).cpu().numpy()
    sl = torch.log(shared[3])
    po, pe = pc1_scores(torch.log(res['oracle']['h']), sl), pc1_scores(torch.log(res['energy']['h']), sl)
    lo, le = torch.log(res['oracle']['h']).cpu().numpy(), torch.log(res['energy']['h']).cpu().numpy()
    summary = dict(args=vars(args), t_star=T_STAR,
                   mean_mse=dict(ab2=float(ab2[1].mean()), shared=float(shared[1].mean()), oracle=float(res['oracle']['mse'].mean()), energy=float(res['energy']['mse'].mean())),
                   mean_score_rms=dict(ab2=float(ab2[2].mean()), shared=float(shared[2].mean()), oracle=float(res['oracle']['score'].mean()), energy=float(res['energy']['score'].mean())),
                   t_mean={a: res[a]['t'].mean(0).tolist() for a in res}, t_std={a: res[a]['t'].std(0).tolist() for a in res},
                   corr_logh_oracle_energy_per_sample=[corr(lo[i], le[i]) for i in range(b)],
                   corr_pc1_oracle_energy=corr(po, pe),
                   corr_pc1_with_u0=dict(oracle=corr(po, u0), energy=corr(pe, u0)),
                   corr_pc1_with_cfg_gap=dict(oracle=corr(po, gap), energy=corr(pe, gap)),
                   energy_beats_shared_frac=float((res['energy']['mse'] < shared[1]).float().mean()), logs=logs)
    summary['corr_logh_oracle_energy_mean'] = float(np.mean(summary['corr_logh_oracle_energy_per_sample']))
    json.dump(summary, open(f'{args.out}/summary.json', 'w'), indent=1)
    torch.save(dict(ref_idx=list(range(b)), shared=dict(h=shared[3].cpu(), c=shared[4].cpu(), mse=shared[1].cpu()), ab2=dict(mse=ab2[1].cpu()),
                    **{a: {k: v.cpu() for k, v in res[a].items()} for a in res}, u0=u0, cfg_gap=gap), f'{args.out}/persample.pt')
    plot_schedules(res, shared[5][0].cpu().numpy(), f'{args.out}/panels/schedules.png')
    plot_scatter(po, pe, summary['corr_pc1_oracle_energy'], f'{args.out}/panels/oracle_vs_energy.png')
    vae = load_vae()
    images_panel(vae, [ref.cpu(), shared[0].cpu(), res['oracle']['x'].cpu(), res['energy']['x'].cpu()], f'{args.out}/panels/images.png')
    print(json.dumps({k: summary[k] for k in ('mean_mse', 'mean_score_rms', 'corr_pc1_oracle_energy', 'corr_logh_oracle_energy_mean')}), flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
