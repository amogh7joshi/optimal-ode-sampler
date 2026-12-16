"""Official DSS (MCG-NJU/NeuralSolver) search on our FlowDCN-XL: official NeuralSolverSampler + TrajsTrainer + Lion, plain-torch loop; converts to control JSON and checks equivalence."""
import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, 'flowdcn/scripts')
sys.path.insert(0, 'flowdcn/vendor/pylib')

import numpy as np
import torch
import tyro
from lion_pytorch import Lion

import flowdcn_common as fc
import gen_arm_fdcn as gf
from sit_common import make_pairs

F = fc.F
NS = f'{F}/vendor/NeuralSolver/src/diffusion'


def load_ns(name, rel):
    spec = importlib.util.spec_from_file_location(name, f'{NS}/{rel}')
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m  # NeuralSolver's src.diffusion.* shadow FlowDCN's (same package name, nn.Module-based samplers)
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
    budget_s: float = 1380.0
    max_iters: int = 100000
    batch: int = 16
    lr: float = 1e-2
    teacher_steps: int = 100
    eq_n: int = 64
    name: str = 'dss_fdcn_N10'
    seed: int = 0
    ckpt: str = ''
    ckpt_every_s: float = 900.0


class CondOnly(torch.nn.Module):
    """Training guidance is cfg=1 (min=max_cfg_aug=1.0), so uncond + 1*(cond-uncond) = cond: run the cond half only."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, t, y):
        b = x.shape[0] // 2
        c = self.net(x[b:], t[b:], y[b:])
        return torch.cat([c, c])


def make_sampler(cls, n, guidance, **kw):
    return cls(num_steps=n, scheduler=sched.LinearScheduler(), w_scheduler=sched.LinearScheduler(), step_fn=neural.ode_step_fn,
               null_class=fc.NULL, guidance_fn=guid.simple_guidance_fn, guidance=guidance, **kw)


def main(a: Args):
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    net = fc.load_model()
    target = euler.EulerSampler(scheduler=sched.LinearScheduler(), w_scheduler=sched.LinearScheduler(), step_fn=euler.ode_step_fn, null_class=fc.NULL,
                                guidance_fn=guid.simple_guidance_fn, num_steps=a.teacher_steps, guidance=1.375).to(fc.DEV)
    source = make_sampler(neural.NeuralSolverSampler, a.n, 1.375).to(fc.DEV)
    trainer = strain.TrajsTrainer(min_cfg_aug=1.0, max_cfg_aug=1.0)
    trainer.setup(target, source)
    for p in target.parameters():
        p.requires_grad_(False)
    opt = Lion(source.parameters(), lr=a.lr, weight_decay=0.0)
    wrapped = CondOnly(net)
    t0, it = time.time(), 0
    if a.ckpt and os.path.exists(a.ckpt):
        st = torch.load(a.ckpt, map_location=fc.DEV)
        source.load_state_dict(st['source'])
        opt.load_state_dict(st['opt'])
        it = st['it']
        t0 = time.time() - st['elapsed']
        torch.manual_seed(a.seed + it)
        print(f'resumed from {a.ckpt} at iter {it}', flush=True)
    last_save = time.time()
    while time.time() - t0 < a.budget_s and it < a.max_iters:
        x = torch.randn(a.batch, 4, 32, 32, device=fc.DEV)
        y = torch.randint(0, 1000, (a.batch,), device=fc.DEV)
        loss = trainer([wrapped], x, y)['loss']
        opt.zero_grad()
        loss.backward()
        opt.step()
        it += 1
        if it % 20 == 0 or it <= 3:
            print(f'iter {it} loss {loss.item():.5f} elapsed {time.time() - t0:.0f}s', flush=True)
        if a.ckpt and time.time() - last_save > a.ckpt_every_s:
            torch.save(dict(source=source.state_dict(), opt=opt.state_dict(), it=it, elapsed=time.time() - t0), a.ckpt + '.tmp')
            os.replace(a.ckpt + '.tmp', a.ckpt)
            last_save = time.time()
    train_s = time.time() - t0
    if a.ckpt:
        torch.save(dict(source=source.state_dict(), opt=opt.state_dict(), it=it, elapsed=train_s), a.ckpt + '.tmp')
        os.replace(a.ckpt + '.tmp', a.ckpt)
    with torch.no_grad():
        dt = source._raw_timedeltas.detach().cpu().double().numpy()  # the official sampler steps with the raw timedeltas, softmax is only its report
        C = np.tril(source._raw_solver_coeffs.detach().cpu().double().numpy(), -1)
    n = a.n
    if n <= 6:
        for i in (n - 2, n - 1):
            for j in range(i - 1):
                C[i, j] = 0.0  # official sampler skips these terms for num_steps <= 6
    source.guidance = fc.CFG
    noise, y = make_pairs(20, a.eq_n, balanced=True)
    noise, y = noise.to(fc.DEV), y.to(fc.DEV)
    with torch.no_grad():
        off = torch.cat([source(net, noise[i:i + 32], y[i:i + 32]) for i in range(0, a.eq_n, 32)])
        ours = torch.cat([gf.ga.multistep(net, noise[i:i + 32], y[i:i + 32], dt, C, fc.CFG, True) for i in range(0, a.eq_n, 32)])
    err = (off - ours).abs().max().item()
    rel = ((off - ours).norm() / off.norm()).item()
    print(f'equivalence on {a.eq_n} noises: max abs {err:.3e} rel L2 {rel:.3e} (|x| max {off.abs().max().item():.2f})', flush=True)
    out = dict(family='dss', n=n, stage='official_neuralsolver_search', model='FlowDCN-XL', dt=dt.tolist(), C=C.tolist(), n_params=n * (n + 1) // 2,
               calib=f'online random noise+labels, batch {a.batch}, {it} iters ({it * a.batch} trajectories), teacher Euler-{a.teacher_steps} trajectories at train cfg 1.0',
               iters=it, batch=a.batch, optimizer=f'Lion lr {a.lr}', loss='TrajsTrainer (config trajscut_fm_flowdcn_b_lion_t100)', train_gpu_s=train_s,
               gpu_h=train_s / 3600, equiv_max_abs=err, equiv_rel_l2=rel, equiv_n=a.eq_n)
    json.dump(out, open(f'{F}/controlled/controls/{a.name}.json', 'w'), indent=1)
    print('wrote', a.name, flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
