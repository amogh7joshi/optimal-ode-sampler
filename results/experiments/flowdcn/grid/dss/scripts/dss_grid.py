"""Official DSS recipe (softmax dt, final-state Huber, Lion 1e-2, batch 32, 1565 iters, Euler-100 cfg-1 teacher) searched on the evaluated model itself; DSS_MODEL=sit|flowdcn. --gate checks init solver == Euler-N and times training iterations; otherwise trains and writes a control JSON."""
import importlib.util
import json
import os
import sys
import time

MODEL = os.environ['DSS_MODEL']
if MODEL == 'sit':
    os.environ.setdefault('SIT_GUIDANCE', 'g1375c4')
from dataclasses import dataclass

for p in ('flowdcn/scripts', 'flowdcn/vendor/pylib',
          'sit_xl2/scripts', 'sit_xl2/bench/scripts'):
    sys.path.insert(0, p)

import numpy as np
import torch
import tyro
from lion_pytorch import Lion

import flowdcn_common as fc

if os.environ['DSS_MODEL'] != 'sit':
    import gen_arm_fdcn as gf
from sit_common import make_pairs  # same balanced pairs for both models

SIT = MODEL == 'sit'
if SIT:
    import gen_arm as ga
    import sit_common as sc
    DEV, NULL, CFG, load_model = sc.DEV, sc.NULL, 1.375, sc.load_model
    CTL = 'sit_xl2/controlled/controls'
else:
    ga = gf.ga
    DEV, NULL, CFG, load_model = fc.DEV, fc.NULL, fc.CFG, fc.load_model
    CTL = f'{fc.F}/controlled/controls'
F = fc.F
NS = f'{F}/vendor/NeuralSolver/src/diffusion'


def load_ns(name, rel):
    spec = importlib.util.spec_from_file_location(name, f'{NS}/{rel}')
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m  # NeuralSolver's src.diffusion.* shadow FlowDCN's (same package name)
    spec.loader.exec_module(m)
    return m


for nm, rel in [('base.guidance', 'base/guidance.py'), ('base.scheduling', 'base/scheduling.py'), ('base.sampling', 'base/sampling.py'),
                ('flow_matching.scheduling', 'flow_matching/scheduling.py')]:
    load_ns(f'src.diffusion.{nm}', rel)
guid = sys.modules['src.diffusion.base.guidance']
sched = sys.modules['src.diffusion.flow_matching.scheduling']
neural = load_ns('src.diffusion.flow_matching.neuralsolver', 'flow_matching/neuralsolver.py')
euler = load_ns('src.diffusion.flow_matching.sampling', 'flow_matching/sampling.py')
strain = load_ns('src.diffusion.solver_training', 'solver_training.py')


@dataclass
class Args:
    n: int = 10
    dt_param: str = 'softmax'
    final_huber: bool = True
    batch: int = 4
    accum: int = 8
    max_iters: int = 1565
    lr: float = 1e-2
    teacher_steps: int = 100
    budget_s: float = 1e9
    eq_n: int = 64
    snap_every: int = 250
    name: str = 'dssgrid_N10'
    gate: bool = False
    gate_ns: tuple[int, ...] = (3, 4, 5, 6)
    seed: int = 0
    ckpt: str = ''
    ckpt_every_s: float = 900.0


class SoftmaxSolverSampler(neural.NeuralSolverSampler):
    """Paper Sec. 4 parametrisation: dt = softmax(r) (sums to 1), r init 1.0, coefficients init 0; steps with the same dt that TrajsTrainer uses to pick targets."""

    def _register_parameters(self, num_steps):
        self._raw_solver_coeffs = torch.nn.Parameter(torch.zeros(num_steps, num_steps))
        self._raw_timedeltas = torch.nn.Parameter(torch.ones(num_steps))

    def step_deltas(self):
        return torch.softmax(self._raw_timedeltas, dim=0)

    def _impl_sampling(self, net, images, labels):
        batch_size = images.shape[0]
        labels = torch.cat([torch.full_like(labels, self.null_class), labels], dim=0)
        x = images
        preds, trajs = [], [x]
        t_cur = torch.zeros(batch_size, device=images.device, dtype=images.dtype)
        timedeltas = self.step_deltas().to(images.dtype)
        coeffs = self._raw_solver_coeffs.to(images.dtype)
        n = self.num_steps
        for i in range(n):
            out = self.guidance_fn(net(torch.cat([x, x]), t_cur.repeat(2), labels), self.guidance)
            preds.append(out)
            v = torch.zeros_like(out)
            csum = 0.0
            for j in range(i):
                if n <= 6 and i >= n - 2 and j != i - 1:
                    continue
                v = v + coeffs[i, j] * preds[j]
                csum = csum + coeffs[i, j]
            v = v + (1 - csum) * preds[-1]
            x = x + v * timedeltas[i]
            t_cur = t_cur + timedeltas[i]
            trajs.append(x)
        return trajs


class CondOnly(torch.nn.Module):
    """Search guidance is cfg=1 (min=max_cfg_aug=1.0), so uncond + 1*(cond-uncond) = cond: run the cond half only."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, t, y):
        b = x.shape[0] // 2
        c = self.net(x[b:], t[b:], y[b:])
        return torch.cat([c, c])


def export(source, a):
    """(dt, C) exactly as the sampler steps, with the N<=6 skipped terms zeroed."""
    with torch.no_grad():
        dt = (source.step_deltas() if a.dt_param == 'softmax' else source._raw_timedeltas).detach().cpu().double().numpy()
        C = np.tril(source._raw_solver_coeffs.detach().cpu().double().numpy(), -1)
    if a.n <= 6:
        for i in (a.n - 2, a.n - 1):
            for j in range(i - 1):
                C[i, j] = 0.0
    return dt, C


def run_gate(a, xl, mk, target, wrapped):
    """Init solver (C=0, dt=softmax(1)=1/N) vs Euler-N through the evaluation path, then 2 timed train iterations at N=6."""
    noise, y = make_pairs(20, 32, balanced=True)
    noise, y = noise.to(DEV), y.to(DEV)
    ok = True
    for n in a.gate_ns:
        src = SoftmaxSolverSampler(num_steps=n, step_fn=neural.ode_step_fn, guidance=CFG, **mk).to(DEV)
        dt, C = export(src, Args(n=n))
        with torch.no_grad():
            off = src(xl, noise, y)
            ours = ga.multistep(xl, noise, y, dt, C, CFG, True)
            eul = ga.multistep(xl, noise, y, np.full(n, 1.0 / n), np.zeros((n, n)), CFG, True)
        r_eval, r_euler = [((p - q).norm() / q.norm()).item() for p, q in ((off, ours), (ours, eul))]
        ok &= r_eval < 1e-3 and r_euler < 1e-4
        print(f'GATE N{n}: official sampler vs eval-path multistep rel L2 {r_eval:.3e}; init vs Euler-{n} rel L2 {r_euler:.3e}', flush=True)
    n = 6
    source = SoftmaxSolverSampler(num_steps=n, step_fn=neural.ode_step_fn, guidance=1.0, **mk).to(DEV)
    trainer = strain.TrajsReWeightTrainer(min_cfg_aug=1.0, max_cfg_aug=1.0)
    trainer.setup(target, source)
    opt = Lion(source.parameters(), lr=a.lr, weight_decay=0.0)
    for it in range(2):
        torch.cuda.synchronize()
        t0 = time.time()
        opt.zero_grad()
        for _ in range(a.accum):
            loss = trainer([wrapped], torch.randn(a.batch, 4, 32, 32, device=DEV), torch.randint(0, 1000, (a.batch,), device=DEV)) ['loss'] / a.accum
            loss.backward()
        opt.step()
        torch.cuda.synchronize()
        print(f'TIMING N{n} iter {it}: {time.time() - t0:.1f}s (batch {a.batch * a.accum}) mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)
    print('GATE', 'PASS' if ok else 'FAIL', flush=True)
    sys.exit(0 if ok else 1)


def main(a: Args):
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    xl = load_model()
    mk = dict(scheduler=sched.LinearScheduler(), w_scheduler=sched.LinearScheduler(), null_class=NULL, guidance_fn=guid.simple_guidance_fn)
    target = euler.EulerSampler(step_fn=euler.ode_step_fn, num_steps=a.teacher_steps, guidance=1.0, **mk).to(DEV)
    cls = SoftmaxSolverSampler if a.dt_param == 'softmax' else neural.NeuralSolverSampler
    source = cls(num_steps=a.n, step_fn=neural.ode_step_fn, guidance=1.0, **mk).to(DEV)
    trainer = (strain.TrajsReWeightTrainer if a.final_huber else strain.TrajsTrainer)(min_cfg_aug=1.0, max_cfg_aug=1.0)
    trainer.setup(target, source)
    for p in target.parameters():
        p.requires_grad_(False)
    opt = Lion(source.parameters(), lr=a.lr, weight_decay=0.0)
    wrapped = CondOnly(xl)
    if a.gate:
        return run_gate(a, xl, mk, target, wrapped)
    t0, it, snaps = time.time(), 0, []
    if a.ckpt and os.path.exists(a.ckpt):
        st = torch.load(a.ckpt, map_location=DEV)
        source.load_state_dict(st['source'])
        opt.load_state_dict(st['opt'])
        it, snaps = st['it'], st['snaps']
        t0 = time.time() - st['elapsed']
        torch.manual_seed(a.seed + it)
        print(f'resumed from {a.ckpt} at iter {it}', flush=True)
    last_save = time.time()
    while time.time() - t0 < a.budget_s and it < a.max_iters:
        opt.zero_grad()
        tot = 0.0
        for _ in range(a.accum):
            x = torch.randn(a.batch, 4, 32, 32, device=DEV)
            y = torch.randint(0, 1000, (a.batch,), device=DEV)
            loss = trainer([wrapped], x, y)['loss'] / a.accum
            loss.backward()
            tot += loss.item()
        opt.step()
        it += 1
        if it % 20 == 0 or it <= 3:
            print(f'iter {it} loss {tot:.5f} dt_sum {float(source._raw_timedeltas.sum()) if a.dt_param == "raw" else 1.0:.4f} elapsed {time.time() - t0:.0f}s', flush=True)
        if it % a.snap_every == 0:
            dt, C = export(source, a)
            snaps.append(dict(it=it, dt=dt.tolist(), C=C.tolist()))
        if a.ckpt and time.time() - last_save > a.ckpt_every_s:
            torch.save(dict(source=source.state_dict(), opt=opt.state_dict(), it=it, snaps=snaps, elapsed=time.time() - t0), a.ckpt + '.tmp')
            os.replace(a.ckpt + '.tmp', a.ckpt)
            last_save = time.time()
    train_s = time.time() - t0
    if a.ckpt:
        torch.save(dict(source=source.state_dict(), opt=opt.state_dict(), it=it, snaps=snaps, elapsed=train_s), a.ckpt + '.tmp')
        os.replace(a.ckpt + '.tmp', a.ckpt)
    dt, C = export(source, a)
    source.guidance = CFG
    noise, y = make_pairs(20, a.eq_n, balanced=True)
    noise, y = noise.to(DEV), y.to(DEV)
    ref = euler.EulerSampler(step_fn=euler.ode_step_fn, num_steps=250, guidance=CFG, **mk).to(DEV)
    with torch.no_grad():
        off = torch.cat([source(xl, noise[i:i + 32], y[i:i + 32]) for i in range(0, a.eq_n, 32)])
        ours = torch.cat([ga.multistep(xl, noise[i:i + 32], y[i:i + 32], dt, C, CFG, True) for i in range(0, a.eq_n, 32)])
        gt = torch.cat([ref(xl, noise[i:i + 32], y[i:i + 32]) for i in range(0, a.eq_n, 32)])
    rel = ((off - ours).norm() / off.norm()).item()
    err250 = ((ours - gt).norm() / gt.norm()).item()
    print(f'equivalence official vs ours on XL: rel L2 {rel:.3e}; final-state rel L2 vs Euler-250 cfg {CFG}: {err250:.4f}; dt sum {dt.sum():.4f}', flush=True)
    out = dict(family='dss', n=a.n, stage='dss_fix_search', model=MODEL, dt_param=a.dt_param, final_huber=a.final_huber,
               dt=dt.tolist(), C=C.tolist(), dt_sum=float(dt.sum()), iters=it, batch=a.batch * a.accum, samples=it * a.batch * a.accum,
               optimizer=f'Lion lr {a.lr} wd 0', teacher=f'Euler-{a.teacher_steps} at cfg 1.0 on the evaluated XL', train_gpu_s=train_s, equiv_rel_l2=rel,
               xl_final_rel_l2_vs_euler250=err250, snapshots=snaps)
    json.dump(out, open(f'{CTL}/{a.name}.json', 'w'), indent=1)
    print('wrote', a.name, flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
