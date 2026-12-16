"""Running costs added to the terminal objective of design_edm2.py (--running C5|C6|C7), anchored to the model's actual behaviour along teacher / exact PF-ODE paths.
C5 sum_{k=1..N-1} MMD^2(pool(c_in(s_k) x_k), pool(c_in(s_k) x^T(s_k))): solver states vs Heun-64 teacher states at the same sigma (unpaired, 512 bank noises).
C6 sum_{k=1..N-1} MMD^2(pool(D(x_k, s_k) / 0.5), pool(D(x^T(s_k), s_k) / 0.5)): guided denoiser output at solver states vs at teacher states (no extra NFE; teacher D precomputed).
Teacher features are linearly interpolated in log sigma between the teacher's own 64 grid sigmas. pool = avg_pool2d 8x8 of the 4x64x64 latent (256-d); KID cubic kernel unbiased MMD^2.
C7 sum_{k=0..N-1} mean (x_{k+1} - Heun_sub(sg(x_k), s_k -> s_{k+1}))^2: local defect of each solver step vs an 8-sub-step Heun solve of the exact PF-ODE (no grad through the sub-solve)."""
import json

import torch
import torch.nn.functional as F

import oc_edm2 as oc

DEV = 'cuda'
SIGMA_DATA = 0.5
POOL = 8
RUNNING = ('C5', 'C6', 'C7')
TRAJ = oc.X / 'running_v2' / 'teacher_traj.pt'
FEATURE = 'avg_pool2d 8x8 of the 4x64x64 latent (256-d): C5 state x c_in = 1/sqrt(s^2 + 0.25), C6 guided D / 0.5; KID cubic kernel unbiased MMD^2 vs 512 teacher samples, teacher interpolated in log sigma'


def load_teacher(path, kind):
    """Pooled teacher features on its own grid [64, 512, 256] (C5 raw states, C6 guided D / sigma_data) and the descending log sigmas."""
    d = torch.load(path)
    z = d['states'] if kind == 'C5' else d['dens']
    f = torch.stack([F.avg_pool2d(z[:, i].to(DEV).float(), POOL).flatten(1) for i in range(z.shape[1])])
    return dict(f=f if kind == 'C5' else f / SIGMA_DATA, logt=d['sigmas'].to(DEV).float().log(), state=kind == 'C5')


def cin(s):
    return 1.0 / (s * s + SIGMA_DATA ** 2).sqrt()


def teacher_at(teach, s):
    """Teacher features at (detached) sigma s, linear in log sigma between bracketing grid points."""
    logt = teach['logt']
    ls = s.log().clamp(logt[-1], logt[0])
    j = int(torch.searchsorted(-logt, -ls.view(1)).clamp(1, len(logt) - 1))
    a = (logt[j - 1] - ls) / (logt[j - 1] - logt[j])
    f = (1 - a) * teach['f'][j - 1] + a * teach['f'][j]
    return f * cin(s) if teach['state'] else f


@torch.no_grad()
def fine_solve(ctx, x, labels, s0, s1, sub):
    """Exact PF-ODE reference for one solver step: Heun with sub log-uniform sub-steps s0 -> s1 (2 * sub guided calls)."""
    t = torch.exp(torch.linspace(float(s0.log()), float(s1.log()), sub + 1, device=x.device))
    for i in range(sub):
        d = (x - oc.guided(ctx['net'], ctx['gnet'], ctx['w'], x, t[i], labels)) / t[i]
        xn = x + (t[i + 1] - t[i]) * d
        d2 = (xn - oc.guided(ctx['net'], ctx['gnet'], ctx['w'], xn, t[i + 1], labels)) / t[i + 1]
        x = x + (t[i + 1] - t[i]) * 0.5 * (d + d2)
    return x


def running_term(kind, ctx, labels, traj, z, sig, teach, sub):
    """Running cost of one rollout from its trajectory [(x_k, D_k)] (rollout traj=) and terminal latents z."""
    s = sig.detach()
    xs = [x for x, _ in traj] + [z]
    tot = 0.0
    if kind == 'C7':
        for k in range(len(s) - 1):
            tot = tot + (xs[k + 1] - fine_solve(ctx, xs[k].detach(), labels, s[k], s[k + 1], sub)).pow(2).mean()
        return tot
    for k in range(1, len(s) - 1):
        q = xs[k] * cin(s[k]) if kind == 'C5' else traj[k][1] / SIGMA_DATA
        tot = tot + oc.mmd2(F.avg_pool2d(q, POOL).flatten(1), teacher_at(teach, s[k]))
    return tot


@torch.no_grad()
def running_init(ctx, kind, val, sig, C, xi, teach, sub, n=128):
    """Normaliser: running cost of the init control on the first n val samples."""
    traj = []
    z = oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], val[0][:n], val[1][:n], sig, C, xi, traj=traj)
    return max(abs(float(running_term(kind, ctx, val[1][:n], traj, z, sig, teach, sub))), 1e-12)


def select_lam(names, out_dir):
    """lam_run of the sweep control with the lowest terminal val objective (val_best)."""
    ps = [json.load(open(f'{out_dir}/{nm}.json')) for nm in names.split(',')]
    return min(ps, key=lambda p: p['val_best'])['lam_run'], {p['name']: p['val_best'] for p in ps}


def describe(kind, n, sub):
    return dict(running_feature=FEATURE if kind != 'C7' else f'latent MSE to a {sub}-sub-step Heun solve from detached x_k',
                extra_nfe_per_sample_iter=2 * sub * n if kind == 'C7' else 0, sub_steps=sub if kind == 'C7' else None)
