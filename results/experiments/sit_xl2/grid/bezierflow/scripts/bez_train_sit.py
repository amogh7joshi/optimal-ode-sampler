"""Official BezierFlow (KAIST-Visual-AI-Group) on our SiT-XL/2 (g1375c4): official BFTrainer / Euler student / interpolant converter, our model loader (all-channel CFG 1.375).
Teacher data = RK45 (scipy, rtol/atol 1e-6, official RK45 settings) samples; then train per NFE, convert to control JSON (explicit affine Euler), check equivalence vs the official sampler."""
import json
import os
import sys
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

F = 'sit_xl2/grid/bezierflow'
V = 'flowdcn/vendor/BezierFlow'
for p in (f'{F}/scripts', V, 'sit_xl2/scripts'):
    sys.path.insert(0, p)
os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import torch
import tyro
from scipy import integrate

import sit_fc as fc
import noise_schedulers as nsch
import trainer as bft
from dataset import BFDataset, load_data_from_dir
from sit_common import load_vae, make_pairs
from samplers.euler import Euler
from samplers.general_solver import ODESolver
from utils import set_seed_everything

for nm in ('_visual_times', '_visual_curves'):
    setattr(bft.BFTrainer, nm, lambda self: None)  # plotting only
bft.save_gif = bft.save_gif_si = lambda *a, **k: None

CFG_FN = fc.guided_velocity


@dataclass
class Args:
    ns: list[int] = field(default_factory=lambda: [10])
    rounds: int = 5
    gen_n: int = 100
    eq_n: int = 64
    tag: str = 'bezgrid_sit'
    data_dir: str = f'{F}/data/rk45_g1375c4_seed0'
    log_dir: str = f'{F}/logs/train'
    control: bool = True
    gen_only: bool = False
    gate: bool = False


def make_model_fn(net):
    def model_fn(x, _, t, condition=None, unconditional_condition=None, *args, **kw):
        b = x.shape[0]
        out = net(torch.cat([x, x]), torch.cat([t, t]), torch.cat([condition, unconditional_condition]))
        cond, unc = out.chunk(2)
        return (unc + fc.CFG * (cond - unc)).float()
    return model_fn


def make_decode(vae):
    def decode(x):
        return vae.decode(x.to(vae.dtype) / 0.18215).sample
    return decode


@torch.no_grad()
def gen_teacher(net, vae, a, orig):
    os.makedirs(a.data_dir, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    lat_all = torch.randn(a.gen_n, 4, 32, 32, generator=g)
    y_all = torch.randint(0, 1000, (a.gen_n,), generator=g)
    for s in range(0, a.gen_n, 10):
        lat, y = lat_all[s:s + 10].to(fc.DEV), y_all[s:s + 10].to(fc.DEV)
        shape = lat.shape

        def ode(t, flat):
            x = torch.from_numpy(flat).to(fc.DEV, torch.float32).view(shape)
            return CFG_FN(net, x, float(t), y).cpu().reshape(-1).numpy()

        sol = integrate.solve_ivp(ode, (orig.eps, orig.T), lat.cpu().reshape(-1).numpy(), method='RK45', rtol=1e-6, atol=1e-6)
        x1 = torch.from_numpy(sol.y[:, -1]).to(fc.DEV, torch.float32).view(shape)
        img = make_decode(vae)(x1)
        print(f'teacher {s + 10}/{a.gen_n} nfe {sol.nfev}', flush=True)
        for j in range(len(lat)):
            torch.save(dict(latent=lat[j].cpu(), img=img[j].cpu(), c=y[j].cpu(), uc=torch.tensor(fc.NULL)), f'{a.data_dir}/latent_{s + j:06d}.pt')


def coeffs(new, orig, s1, s2):
    """Same math as noise_schedulers.make_interpolant_converter.u_bar, returning the scalars."""
    a1, s_1, da1, ds1 = new.marginal_alpha(s1), new.marginal_std(s1), new.dalpha_dt(s1), new.dsigma_dt(s1)
    a2, s_2 = new.marginal_alpha(s2), new.marginal_std(s2)
    t1 = orig.inverse_lambda(torch.log(a1) - torch.log(s_1))
    t2 = orig.inverse_lambda(torch.log(a2) - torch.log(s_2))
    at, st, dat, dst = orig.marginal_alpha(t1), orig.marginal_std(t1), orig.dalpha_dt(t1), orig.dsigma_dt(t1)
    drb = (da1 * s_1 - a1 * ds1) / (s_1 ** 2)
    dr = (dat * st - at * dst) / (st ** 2)
    dts = drb / dr
    c = s_1 / st
    dc = (st * ds1 - s_1 * dst * dts) / (st ** 2)
    return c, dc, dts, t2


def run(a: Args, n, net, vae, orig, targets):
    desc = f'{a.tag}_N{n}'
    log = f'{a.log_dir}/{desc}'
    os.makedirs(log, exist_ok=True)
    lat, img, c, uc = targets
    new = nsch.get_scheduler('si')(p_order=32, orig_sched=orig)
    solver = Euler(new, 'v_prediction', 'v')
    wrapped = nsch.make_interpolant_converter(orig, new, make_model_fn(net), ODESolver(orig, 'v_prediction', 'v'))
    tr = SimpleNamespace(train=BFDataset(lat[:50], img[:50], c[:50], uc[:50]), valid=BFDataset(lat[50:100], img[50:100], c[50:100], uc[50:100]))
    tc = bft.TrainingConfig(train_data=tr.train, valid_data=tr.valid, train_batch_size=2, valid_batch_size=10, lr_time_1=0.005, lr_time_2=0.1, min_lr_time_1=0.00005,
                            min_lr_time_2=0.000001, patient=5, lr_time_decay=0.8, momentum_time_1=0.9, weight_decay_time_1=0.0, loss_type='LPIPS', visualize=False, init_from=None)
    mc = bft.ModelConfig(net=wrapped, decoding_fn=make_decode(vae), original_schedule=orig, noise_schedule=new, solver=solver, solver_name='euler', order=3, steps=n,
                         resolution=32, channels=4, time_mode='time', solver_extra_params=dict(save_traj=False, use_last_step=False), snapshot_path=log, device=torch.device('cuda'))
    t0 = time.time()
    trainer = bft.BFTrainer(mc, tc)
    if a.gate:
        ts = torch.cat([trainer.timesteps1, trainer.timesteps2]).to(fc.DEV)
        new.to(fc.DEV)
    else:
        trainer.train(a.rounds)
        snap = torch.load(f'{log}/best.pt', map_location='cpu')
        new.load_state_dict(snap['scheduler_params'])
        new.to(fc.DEV)
        ts = snap['best_t_steps'].to(fc.DEV)
    train_s = time.time() - t0
    s1, s2 = ts[:n + 1], ts[n + 1:]
    assert len(s2) == n + 1
    a_l, b_l, c_l, tau_l, dt_l = [], [], [], [], []
    with torch.no_grad():
        for i in range(n):
            cs, dc, dts, t2 = coeffs(new, orig, s1[i], s2[i])
            ds = (s1[i + 1] - s1[i])
            a_l.append((1 + ds * dc / cs).item())
            b_l.append((ds * cs * dts).item())
            c_l.append(cs.item())
            tau_l.append(t2.item())
            dt_l.append(ds.item())
        noise, y = make_pairs(20, a.eq_n, balanced=True)
        noise, y = noise.to(fc.DEV), y.to(fc.DEV)
        null = torch.full_like(y, fc.NULL)
        p = dict(a=a_l, b=b_l, c_in=c_l, tau=tau_l)
        off, ours = [], []
        for i in range(0, a.eq_n, 32):
            off.append(solver.sample_simple(wrapped, noise[i:i + 32], s1, s2, NFEs=n, condition=y[i:i + 32], unconditional_condition=null[i:i + 32]))
            ours.append(fc.affine_rollout(net, noise[i:i + 32], y[i:i + 32], p))
        off, ours = torch.cat(off), torch.cat(ours)
    if a.gate:
        eul = noise[:32].to(fc.DEV)
        grid = s1.cpu()
        for k in range(n):
            eul = eul + float(grid[k + 1] - grid[k]) * fc.guided_velocity(net, eul, float(grid[k]), y[:32])
        r_off = ((off - ours).norm() / off.norm()).item()
        r_eul = ((ours[:32] - eul).norm() / eul.norm()).item()
        print(f'GATE N{n}: init converted affine vs official sampler rel L2 {r_off:.3e}; init vs Euler-{n} on the init s1 grid rel L2 {r_eul:.3e}', flush=True)
        return r_off < 1e-3 and r_eul < 1e-3
    err = (off - ours).abs().max().item()
    rel = ((off - ours).norm() / off.norm()).item()
    print(f'N{n} equivalence on {a.eq_n} noises: max abs {err:.3e} rel L2 {rel:.3e}; train {train_s:.0f}s', flush=True)
    out = dict(family='bezierflow', n=n, student='euler', model='SiT-XL/2 g1375c4', dt=dt_l, C=[[0.0] * n for _ in range(n)], a=a_l, b=b_l, c_in=c_l, tau=tau_l,
               s1=s1.tolist(), s2=s2.tolist(), n_params=64 + n + 1,
               calib=f'{len(lat)} RK45(rtol 1e-6) teacher samples at CFG 1.375 all channels (official config: 50 train + 50 valid), {a.rounds} rounds x 25 iters, batch 2, LPIPS-VGG',
               train_gpu_s=train_s, gpu_h=train_s / 3600, equiv_max_abs=err, equiv_rel_l2=rel, equiv_n=a.eq_n,
               note='affine Euler in the learned-scheduler space: z <- a z + b v(z / c_in, tau), output z_N (official decodes z_N); C=0, dt = official Euler step in learned-scheduler time')
    if a.control:
        json.dump(out, open(f'sit_xl2/controlled/controls/bezgrid_sit_N{n}.json', 'w'), indent=1)


def main(a: Args):
    set_seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    net = fc.load_model()
    vae = load_vae()
    orig = nsch.get_scheduler('rf')()
    if len([f for f in os.listdir(a.data_dir) if f.endswith('pt')]) < a.gen_n if os.path.isdir(a.data_dir) else True:
        gen_teacher(net, vae, a, orig)
    if a.gen_only:
        return
    targets = load_data_from_dir(a.data_dir, limit=100)
    oks = [run(a, n, net, vae, orig, targets) for n in a.ns]
    if a.gate:
        print('GATE', 'PASS' if all(oks) else 'FAIL', flush=True)
        sys.exit(0 if all(oks) else 1)


if __name__ == '__main__':
    main(tyro.cli(Args))
