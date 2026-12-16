"""GS (official 3145tttt/GAS code, edm_cifar/vendor/b2/GAS) on EDM CIFAR-10 through the gas_edm2.py port: our teacher, our train loop (resumable), our eval.
CLI: train (our recipe, loss_lpips on pixels), gen (images from a trained port student or the released student, uint8 npy for fid_npy.py)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
E = OUT.parent
GAS = E / 'vendor' / 'b2' / 'GAS'
sys.path.insert(0, str(GAS))
sys.path.append(str(GAS.parent / 'pylib'))

from ml_collections import ConfigDict  # noqa: E402
from torch_ema import ExponentialMovingAverage  # noqa: E402
from src.gas.models import get_gs_wrapper, load_base_model  # noqa: E402

NET_PKL = E / 'ckpt' / 'edm-cifar10-32x32-uncond-vp.pkl'
PORT = dict(lr=1e-3, ema=0.999, batch=8, n_iters=30000, train_size=1400, loss_key='loss_lpips')


def build(nfe):
    cfg = ConfigDict(yaml.safe_load(open(GAS / 'configs/edm/cifar10.yaml')))
    sc = cfg.student_solver_config
    sc.loss_config.loss_type = 'GS'
    sc.loss_config.loss_key = PORT['loss_key']
    sc.steps = nfe
    sc.order = nfe
    mc = cfg.model
    mc.path = str(NET_PKL)
    mc.t_eps = sc.t_eps
    mc.guidance_scale = sc.guidance_scale
    return get_gs_wrapper(load_base_model(mc, torch.device('cuda')), sc)


def save_state(ck, params, opt, ema, step, train_s, done, nfe):
    sd = dict(params=[p.detach().cpu() for p in params], opt=opt.state_dict(), ema=ema.state_dict(), step=step, train_s=train_s, done=done, nfe=nfe, port=PORT)
    torch.save(sd, str(ck) + '.tmp')
    os.replace(str(ck) + '.tmp', ck)


def train(nfe, teacher, n_iters):
    name = f'gs_port_N{nfe}'
    ck = OUT / 'data' / f'{name}.pt'
    state = torch.load(ck, map_location='cpu') if ck.exists() else None
    if state is not None and state['done']:
        print(f'{name}: already done at step {state["step"]}', flush=True)
        return
    t_job = time.time()
    gs = build(nfe)
    params = gs.parameters()
    opt = torch.optim.Adam(params, lr=PORT['lr'])
    ema = ExponentialMovingAverage(params, decay=PORT['ema'])
    n_train, bs = PORT['train_size'], PORT['batch']
    td = torch.load(teacher)
    noise, imgs = td['noise'][:n_train].cuda(), td['images'][:n_train].cuda()
    step, train_s = 0, 0.0
    if state is not None:
        for p, v in zip(params, state['params']):
            p.data.copy_(v.cuda())
        opt.load_state_dict(state['opt'])
        ema.load_state_dict(state['ema'])
        step, train_s = state['step'], state['train_s']
    spe = n_train // bs
    print(f'{name}: start step {step} n_train {n_train} batch {bs} params {sum(p.numel() for p in params)} load {time.time() - t_job:.0f}s', flush=True)
    t0, s0, step0 = time.time(), train_s, step
    while step < n_iters:
        perm = torch.randperm(n_train, generator=torch.Generator().manual_seed(1000 + step // spe))
        idx = perm[(step % spe) * bs:(step % spe + 1) * bs].cuda()
        d = gs.forward([noise[idx], imgs[idx], None, None])
        loss = d['loss_total'].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad()
        ema.update(params)
        step += 1
        train_s = s0 + time.time() - t0
        if step % 100 == 0 or step == 1:
            print(f'{name}: step {step} loss {loss.item():.5f} train_s {train_s:.0f} s/it {(time.time() - t0) / (step - step0):.3f}', flush=True)
        if step % 1000 == 0:
            save_state(ck, params, opt, ema, step, train_s, False, nfe)
    save_state(ck, params, opt, ema, step, train_s, True, nfe)
    print(json.dumps(dict(name=name, step=step, gpu_min=train_s / 60, t_steps=gs.solver.get_time_steps().tolist())), flush=True)


@torch.no_grad()
def gen(nfe, ckpt, trained, seed0, n, out, batch=500):
    gs = build(nfe)
    if trained:
        st = torch.load(ckpt, map_location='cpu')
        ema = ExponentialMovingAverage(gs.parameters(), PORT['ema'])
        ema.load_state_dict(st['ema'])
        ema.copy_to(gs.parameters())
        print(f'port student step {st["step"]} done {st["done"]}', flush=True)
    else:
        gs.load_checkpoint(checkpoint_path=ckpt)
    res = []
    for i in range(0, n, batch):
        seeds = list(range(seed0 + i, seed0 + min(i + batch, n)))
        gens = [torch.Generator('cuda').manual_seed(s % (1 << 32)) for s in seeds]
        z = torch.stack([torch.randn([3, 32, 32], generator=g, device='cuda') for g in gens])
        _, img = gs.student_sampler_fn(z, decode=True)
        res.append((img * 127.5 + 128).clip(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy())
        print(f'gen {i + len(seeds)}/{n}', flush=True)
    np.save(out, np.concatenate(res))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['train', 'gen'])
    p.add_argument('--nfe', type=int, required=True)
    p.add_argument('--teacher', default=str(OUT / 'data' / 'teacher_heun64_n1400.pt'))
    p.add_argument('--iters', type=int, default=PORT['n_iters'])
    p.add_argument('--ckpt')
    p.add_argument('--trained', action='store_true')
    p.add_argument('--seed0', type=int, default=50000)
    p.add_argument('--n', type=int, default=50000)
    p.add_argument('--out')
    a = p.parse_args()
    if a.cmd == 'train':
        train(a.nfe, a.teacher, a.iters)
    else:
        gen(a.nfe, a.ckpt, a.trained, a.seed0, a.n, a.out)


if __name__ == '__main__':
    main()
