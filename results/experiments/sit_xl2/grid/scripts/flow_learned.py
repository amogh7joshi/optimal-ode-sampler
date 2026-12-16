"""LD3 and AMED (official code, via the EDM2 ports in edm2_img512/scripts/learned_edm2.py) on the flow velocity models SiT-XL/2 (g1375c4) and FlowDCN-XL: gate, train.
The flow model (t=0 noise, t=1 data) enters the official samplers as an EDM/VE denoiser: sigma = (1-t)/t, x_ve = x_f / t, D(x_ve, sigma) = x_f + (1-t) v(x_f, t), with the official
default EDM range sigma 80 -> 0.002 (t = 1/81 -> 1/1.002); outputs are mapped back x_f = x_ve / (1 + sigma_min). Teacher = our reference solver (dopri5 tol 1e-5, guided field):
LD3 trains on the stored refs (controlled/refs_calib / refs_val); AMED needs teacher states at its grid times, so it runs the same dopri5 online (official: Heun online)."""
import argparse
import json
import os
import sys
import time
import types

sys.path.insert(0, 'sit_xl2/scripts')
sys.path.insert(0, 'sit_xl2/sota/scripts')
sys.path.insert(0, 'flowdcn/scripts')
sys.path.insert(0, 'edm2_img512/scripts')
sys.path.insert(0, 'cifar10/vendor')

import numpy as np
import torch
from torchdiffeq import odeint

import sit_common as sc
import flowdcn_common as fc
import learned_edm2 as le
from sota_common import make_scheduler

DEV = 'cuda'
SMIN, SMAX, RHO = 0.002, 80.0, 7
SUFFIX = ''
INIT_GRID = 'logsnr'
SEEDS = (123, 124, 125)
TOL = 1e-5


def set_sigma_max(v):
    global SMAX, SUFFIX
    SMAX = float(v)
    SUFFIX = '' if SMAX == 80.0 else '_s' + f'{SMAX:.0e}'.replace('+0', '').replace('+', '')


def set_init_grid(v):
    global INIT_GRID
    INIT_GRID = v


def model_root(model):
    return sc.ROOT if model == 'sit' else fc.F


def grid_dir(model, method):
    return f'{model_root(model)}/grid/ld3_ut' if INIT_GRID == 'uniform_t' else f'{model_root(model)}/grid/{method}{SUFFIX}'


def load_net(model):
    if model == 'sit':
        assert sc.GUIDANCE == 'g1375c4', sc.GUIDANCE
        return sc.load_model(), sc.velocity
    return fc.load_model(), fc.velocity


def load_refs(model, split):
    if model == 'sit':
        return torch.load(sc.guided_path(f'{sc.ROOT}/controlled/refs_{split}.pt'), weights_only=False)[split]
    return torch.load(f'{fc.F}/controlled/refs_{split}.pt', weights_only=False)[split]


def to_flow(x):
    return x / (1.0 + SMIN)


class Tap(torch.nn.Module):
    """Stand-in for the U-Net 8x8 bottleneck AMED reads: middle transformer block tokens (cond half of the CFG batch), 16x16 -> 8x8 avg pool, channels first."""

    def forward(self, x):
        return x

    def block_hook(self, module, inp, out):
        b = out.shape[0] // 2
        f = out[:b].reshape(b, 16, 16, -1).permute(0, 3, 1, 2).float()
        self(torch.nn.functional.avg_pool2d(f, 2))


class FlowDenoiser:
    """(x_ve, sigma, class_labels) -> guided denoised, the EDM interface of the LD3 / diff-sampler code, built on the model's own guided velocity."""

    def __init__(self, net, vel, tap=None):
        self.net, self.vel = net, vel
        self.sigma_min, self.sigma_max = SMIN, SMAX
        self.img_resolution, self.img_channels = 32, 4
        self.model = types.SimpleNamespace(enc={'8x8_block2': tap, '8x8_block3': tap})

    def __call__(self, x, t, class_labels=None, **kw):
        sig = torch.as_tensor(t, device=x.device).reshape(-1)[0].float()
        tf = 1.0 / (1.0 + sig)
        xf = x.float() * tf
        return xf + (1.0 - tf) * self.vel(self.net, xf, tf, class_labels)


class FlowField:
    """dx_f/dt for torchdiffeq (the reference solver's field)."""

    def __init__(self, net, vel, y):
        self.net, self.vel, self.y = net, vel, y

    def __call__(self, t, x):
        return self.vel(self.net, x, t, self.y)


class StubR(torch.nn.Module):
    """AMED predictor fixed at r = 0.5, unit scales: the AMED sampler then is the geometric-midpoint solver on its grid."""
    scale_time, scale_dir = 0, 0

    def forward(self, b, tc, tn, class_labels=None):
        return torch.full((b.shape[0], 1), 0.5, device=b.device)


def install_tap(net):
    tap = Tap()
    net.blocks[len(net.blocks) // 2].register_forward_hook(tap.block_hook)
    return tap


def write_json(path, d):
    with open(path, 'w') as f:
        json.dump(d, f, indent=1)


def append_readme(model, method, line):
    with open(f'{grid_dir(model, method)}/README.md', 'a') as f:
        f.write(line + '\n')


# ---------------- LD3 ----------------
def ld3_setup():
    tr, ds_cls, nsve, unipc = le.ld3_imports()
    ns = nsve(schedule='edm', sigma_min=SMIN, sigma_max=SMAX)
    return tr, ds_cls, ns, unipc(ns, variant='bh2')


def ld3_grid(tr, ns, p1, p2):
    return tr.discretize_model_wrapper(p1, p2, ns.lambda_max, ns.lambda_min, ns, 'lambda', 0.5)()


def ld3_init_params(n, ns):
    """LD3 timestep logits (ones/zeros = uniform logSNR by default); uniform_t sets softmax(p1) proportional to the lambda increments of the grid uniform in flow t from 1/(1+SMAX) to 1/1.002."""
    p1, p2 = torch.ones(n + 1, device=DEV), torch.zeros(n + 1, device=DEV)
    if INIT_GRID == 'uniform_t':
        t = torch.linspace(1.0 / (1.0 + SMAX), 1.0 / 1.002, n + 1, dtype=torch.float64)
        lam = -torch.log((1.0 - t) / t)
        d = lam[1:] - lam[:-1]
        p1 = torch.log(torch.cat([d.mean()[None], d])).float().to(DEV)
    return p1, p2


def ld3_sample(solver, ns, den, noise, y, t1, t2):
    x = solver.sample_simple(model_fn=le.ld3_model(den, ns), x=ns.prior_transformation(noise), timesteps=t1, timesteps2=t2, order=3, NFEs=len(t1) - 1,
                             condition=y, unconditional_condition=None)
    return (x / (1.0 + t1[-1])).float()


def unipc_reference(net, vel, noise, y, sig, name='unipc3'):
    """The model's own classical UniPC-3 (diffusers, the bench unipc3 arm config: bh2, data prediction, lower-order final) run in flow coordinates on the given VE sigma grid."""
    n = len(sig) - 1
    sf = sig / (1.0 + sig)
    sched = make_scheduler(name, n)
    sched.sigmas = torch.tensor(sf, dtype=torch.float32)
    sched.timesteps = torch.arange(n, 0, -1, device=noise.device)
    x = noise * float(sf[0])
    for i, ts in enumerate(sched.timesteps):
        x = sched.step(-vel(net, x, 1.0 - float(sf[i]), y), ts, x).prev_sample
    return x


def ld3_gate(model, net, vel, k=16):
    tr, ds_cls, ns, solver = ld3_setup()
    den = FlowDenoiser(net, vel)
    noise, y = sc.make_pairs(7, k)
    noise, y = noise.to(DEV), y.to(DEV)
    out = {}
    with torch.no_grad():
        for n in (3, 4, 5, 6):
            t1, t2 = ld3_grid(tr, ns, *ld3_init_params(n, ns))
            if INIT_GRID == 'uniform_t':
                tt = 1.0 / (1.0 + t1.double().cpu())
                out[f'N{n}_grid_uniform_t_dev'] = float((tt[1:] - tt[:-1]).std() / (tt[1:] - tt[:-1]).mean())
            a = ld3_sample(solver, ns, den, noise, y, t1, t2)
            b = unipc_reference(net, vel, noise, y, t1.double().cpu().numpy())
            out[f'N{n}'] = le.rel(a, b)
        if SMAX != 80.0:
            d = load_refs(model, 'val')
            nz, yy = d['noise'][:k].to(DEV), d['y'][:k].to(DEV)
            sig = (SMAX ** (1 / RHO) + torch.arange(33, dtype=torch.float64) / 32 * (SMIN ** (1 / RHO) - SMAX ** (1 / RHO))) ** RHO
            out['dpmpp3m_32_vs_refs'] = le.rel(unipc_reference(net, vel, nz, yy, sig.numpy(), 'dpmpp3m'), d['ref'][:k].to(DEV))
    return out


def ld3_dataset(ds_cls, d, lo, k=50):
    """Official 50 train / 50 valid pairs (noise, teacher ref, label); the seed picks a disjoint slice of our refs."""
    idx = range(lo, lo + k)
    return ds_cls([d['noise'][i] for i in idx], [d['noise'][i] for i in idx], [d['ref'][i] for i in idx], [d['y'][i] for i in idx], [None] * k)


def ld3_train(model, n, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, ds_cls, ns, solver = ld3_setup()
    net, vel = load_net(model)
    den = FlowDenoiser(net, vel)
    lo = 50 * SEEDS.index(seed)
    out = f'{grid_dir(model, "ld3")}/N{n}_s{seed}'
    os.makedirs(out, exist_ok=True)
    cfg = tr.TrainingConfig(train_data=ld3_dataset(ds_cls, load_refs(model, 'calib'), lo), valid_data=ld3_dataset(ds_cls, load_refs(model, 'val'), lo), train_batch_size=2, valid_batch_size=25,
                            lr_time_1=0.005, lr_time_2=round(0.1 / n, 8), shift_lr=3.0 * 4 / n, min_lr_time_1=5e-5, min_lr_time_2=1e-6, win_rate=0.5, patient=5,
                            lr_time_decay=0.8, momentum_time_1=0.9, weight_decay_time_1=0.0, loss_type='L2', visualize=False, no_v1=False)
    mc = tr.ModelConfig(net=le.ld3_model(den, ns), decoding_fn=to_flow, noise_schedule=ns, solver=solver, solver_name='uni_pc', order=3, steps=n,
                        prior_bound=round(0.001 * 32 * 32 * 4 / n ** 2, 8), resolution=32, channels=4, time_mode='lambda', solver_extra_params={},
                        snapshot_path=out, device=torch.device(DEV))
    t0 = time.time()
    trainer = tr.LD3Trainer(mc, cfg)
    trainer.params1.data.copy_(ld3_init_params(n, ns)[0])
    trainer.train(2, 3)
    el = time.time() - t0
    with torch.no_grad():
        t1, t2 = ld3_grid(tr, ns, trainer.params1.detach(), trainer.params2.detach())
    best = torch.load(f'{out}/best_v2.pt', weights_only=False)['best_t_steps'].cpu()
    torch.save({'last': torch.cat([t1, t2]).cpu(), 'best': best, 'iters': trainer.cur_iter}, f'{out}/t_steps_grid.pt')
    meta = dict(model=model, nfe=n, seed=seed, gpu_min=el / 60, iters=trainer.cur_iter, n_train=50, n_valid=50, data_slice=[lo, lo + 50], scored='last iterate (t_steps_grid.pt last)',
                teacher='our refs (dopri5 tol 1e-5, guided)', loss='L2 on flow latents at t=1', solver='uni_pc bh2 order 3, lambda time_mode, EDM sigma 80->0.002', init_grid=INIT_GRID,
                last_t=t1.tolist(), last_t2=t2.tolist(), best_t=best.tolist())
    write_json(f'{out}/meta.json', meta)
    print(f'ld3 {model} N{n} s{seed}: iters {trainer.cur_iter} best_val {trainer.best_loss:.5f} {el:.0f}s', flush=True)


def ld3_sampler(model, n, seed, net, vel):
    tr, ds_cls, ns, solver = ld3_setup()
    ts = torch.load(f'{grid_dir(model, "ld3")}/N{n}_s{seed}/t_steps_grid.pt', weights_only=False)['last'].to(DEV)
    return LD3Sampler(solver, ns, FlowDenoiser(net, vel), ts[:n + 1], ts[n + 1:])


class LD3Sampler:
    def __init__(self, solver, ns, den, t1, t2):
        self.solver, self.ns, self.den, self.t1, self.t2 = solver, ns, den, t1, t2

    @torch.no_grad()
    def __call__(self, noise, y):
        return ld3_sample(self.solver, self.ns, self.den, noise, y, self.t1, self.t2)


# ---------------- AMED ----------------
def amed_gate(model, net, vel, k=16):
    su, sa, nets = le.load_amed()
    den = FlowDenoiser(net, vel, install_tap(net))
    noise, y = sc.make_pairs(7, k)
    noise, y = noise.to(DEV), y.to(DEV)
    out = {}
    with torch.no_grad():
        for ns_ in (3, 4):
            off = sa.amed_sampler(den, noise, class_labels=y, num_steps=ns_, sigma_min=SMIN, sigma_max=SMAX, schedule_type='polynomial', schedule_rho=RHO,
                                  afs=False, AMED_predictor=StubR()).float()
            t = su.get_schedule(ns_, SMIN, SMAX, device=DEV, schedule_type='polynomial', schedule_rho=RHO, net=den)
            x = noise * t[0]
            for i in range(ns_ - 1):
                d = (x - den(x, t[i], y)) / t[i]
                tm = (t[i + 1] ** 0.5) * (t[i] ** 0.5)
                xm = x + (tm - t[i]) * d
                x = x + (t[i + 1] - t[i]) * (xm - den(xm, tm, y)) / tm
            out[f'nfe{2 * (ns_ - 1)}'] = le.rel(off, x)
        pred = le.amed_predictor(nets, 3, True)
        z = sa.amed_sampler(den, noise[:4], class_labels=y[:4], num_steps=3, sigma_min=SMIN, sigma_max=SMAX, schedule_type='polynomial', schedule_rho=RHO,
                            afs=True, AMED_predictor=pred)
        out['predictor_smoke_finite'] = bool(torch.isfinite(z).all())
    return out


@torch.no_grad()
def amed_teacher(net, vel, noise, y, t_steps):
    """Reference-solver states at the AMED grid sigmas t_steps[1:], from the student's start state, in VE coordinates."""
    tf = (1.0 / (1.0 + t_steps)).float()
    xf = odeint(FlowField(net, vel, y), noise * float(SMAX / (1.0 + SMAX)), tf, rtol=TOL, atol=TOL, method='dopri5')
    return xf[1:] / tf[1:, None, None, None, None]


def amed_train(model, nfe, seed, cap_s, kimg, bs=64, micro=16, lr=5e-3):
    torch.manual_seed(seed)
    su, sa, nets = le.load_amed()
    net, vel = load_net(model)
    den = FlowDenoiser(net, vel, install_tap(net))
    afs = bool(nfe % 2)
    ns_ = le.amed_steps(nfe, afs)
    pred = le.amed_predictor(nets, ns_, afs)
    opt = torch.optim.Adam(pred.parameters(), lr=lr, betas=[0.9, 0.999], eps=1e-8)
    t_steps = su.get_schedule(ns_, SMIN, SMAX, device=DEV, schedule_type='polynomial', schedule_rho=RHO, net=den)
    common = dict(schedule_type='polynomial', schedule_rho=RHO, predict_x0=True, lower_order_final=True, max_order=3)
    g = torch.Generator(device=DEV).manual_seed(seed)
    t0, seen, tick, tot = time.time(), 0, 0, 0.0
    while seen < kimg * 1000 and time.time() - t0 < cap_s:
        noise = torch.randn(bs, 4, 32, 32, device=DEV, generator=g)
        y = torch.randint(1000, (bs,), device=DEV, generator=g)
        traj = amed_teacher(net, vel, noise, y, t_steps)
        chunks = [[noise[i:i + micro] * SMAX, y[i:i + micro], traj[:, i:i + micro]] for i in range(0, bs, micro)]
        for si in range(ns_ - 1):
            opt.zero_grad(set_to_none=True)
            tc, tn = t_steps[[si]], t_steps[[si + 1]]
            tot = 0.0
            for c in chunks:
                o = sa.amed_sampler(den, c[0] / tc, class_labels=c[1], num_steps=2, sigma_min=tn, sigma_max=tc, afs=afs, denoise_to_zero=False,
                                    return_inters=False, AMED_predictor=pred, step_idx=torch.tensor([si]).reshape(1,), train=True, **common)[0]
                loss = ((o - c[2][si]) ** 2).sum() / bs
                loss.backward()
                tot += loss.item()
                c[0] = c[2][si]
            opt.step()
        seen += bs
        tick += 1
        if tick % 10 == 0 or tick <= 2:
            print(f'amed {model} nfe {nfe} s{seed} traj {seen} loss {tot:.4f} elapsed {time.time() - t0:.0f}s', flush=True)
    el = time.time() - t0
    out = grid_dir(model, 'amed')
    torch.save({'state': pred.state_dict(), 'num_steps': ns_, 'afs': afs}, f'{out}/amed_N{nfe}_s{seed}.pt')
    write_json(f'{out}/amed_N{nfe}_s{seed}.meta.json', dict(model=model, nfe=nfe, seed=seed, gpu_min=el / 60, trajectories=seen, batch=bs, micro=micro, afs=afs, num_steps=ns_,
                                                             teacher=f'dopri5 tol {TOL} guided online at the student grid (our reference solver)', optimizer=f'Adam lr {lr}',
                                                             scored='last iterate (no EMA in the official recipe)', cap_s=cap_s, kimg=kimg))
    print(f'amed {model} nfe {nfe} s{seed}: {seen} traj {el:.0f}s', flush=True)


class AMEDSampler:
    def __init__(self, sa, den, pred, ck):
        self.sa, self.den, self.pred, self.ck = sa, den, pred, ck

    @torch.no_grad()
    def __call__(self, noise, y):
        x = self.sa.amed_sampler(self.den, noise, class_labels=y, num_steps=self.ck['num_steps'], sigma_min=SMIN, sigma_max=SMAX, schedule_type='polynomial',
                                 schedule_rho=RHO, afs=self.ck['afs'], AMED_predictor=self.pred)
        return to_flow(x.float())


def amed_sampler(model, n, seed, net, vel):
    su, sa, nets = le.load_amed()
    ck = torch.load(f'{grid_dir(model, "amed")}/amed_N{n}_s{seed}.pt', weights_only=False)
    pred = le.amed_predictor(nets, ck['num_steps'], ck['afs'])
    pred.load_state_dict(ck['state'])
    return AMEDSampler(sa, FlowDenoiser(net, vel, install_tap(net)), pred, ck)


def make_sampler(model, method, n, seed, net, vel):
    return (ld3_sampler if method == 'ld3' else amed_sampler)(model, n, seed, net, vel)


def gate(model, method):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net, vel = load_net(model)
    res = (ld3_gate if method == 'ld3' else amed_gate)(model, net, vel)
    ok = all(v < (0.1 if k == 'dpmpp3m_32_vs_refs' else 1e-4) for k, v in res.items() if not isinstance(v, bool)) and res.get('predictor_smoke_finite', True)
    res['pass'] = ok
    write_json(f'{grid_dir(model, method)}/gate.json', res)
    append_readme(model, method, f'- gate (tf32 off, 16 seeds): {json.dumps(res)}')
    print('gate', model, method, res, flush=True)
    sys.exit(0 if ok else 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['gate', 'ld3', 'amed'])
    p.add_argument('--model', choices=['sit', 'fdcn'], required=True)
    p.add_argument('--method', choices=['ld3', 'amed'])
    p.add_argument('--n', type=int)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--cap-s', type=float, default=2000)
    p.add_argument('--kimg', type=float, default=20)
    p.add_argument('--sigma-max', type=float, default=80.0)
    p.add_argument('--init-grid', choices=['logsnr', 'uniform_t'], default='logsnr')
    a = p.parse_args()
    set_sigma_max(a.sigma_max)
    set_init_grid(a.init_grid)
    if a.cmd == 'gate':
        gate(a.model, a.method)
    elif a.cmd == 'ld3':
        ld3_train(a.model, a.n, a.seed)
    else:
        amed_train(a.model, a.n, a.seed, a.cap_s, a.kimg)


if __name__ == '__main__':
    main()
