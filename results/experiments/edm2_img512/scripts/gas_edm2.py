"""GS / GAS (official 3145tttt/GAS code, edm_cifar/vendor/b2/GAS) on the EDM2-S guided latent denoiser D = gnet + 1.4 (net - gnet).
Adapter only at the model interface: GAS EDMModel (VP-reparametrised EDM data-prediction model) wrapping solvers_edm2.GuidedDenoiser, sigma in [0.002, 80].
CLI: refs (Heun-64 teacher latents for budget A), check (port + timing), train (resumable, time-capped chunks), shard / merge (50k FID + FD-DINOv2)."""
import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.utils.checkpoint as cp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edm2_common as ec  # noqa: E402
import generate_images as gi  # noqa: E402
import oc_edm2 as oc  # noqa: E402
import solvers_edm2 as se  # noqa: E402
import torch_utils  # noqa: E402

X = ec.X
GAS = X.parent / 'edm_cifar' / 'vendor' / 'b2' / 'GAS'
sys.path.append(str(GAS.parent / 'pylib'))
# GAS R3GAN needs torch_utils.ops from the GAS tree; the edm2 torch_utils (needed to unpickle the nets) stays first
torch_utils.__path__.append(str(GAS / 'torch_utils'))
# the GAS 'src' package is registered explicitly so it cannot collide with any other 'src' on sys.path
src_pkg = types.ModuleType('src')
src_pkg.__path__ = [str(GAS / 'src')]
sys.modules['src'] = src_pkg

from ml_collections import ConfigDict  # noqa: E402
from torch_ema import ExponentialMovingAverage  # noqa: E402
from src.gas.base_model import EDMModel  # noqa: E402
from src.gas.gs_wrapper import GSWrapperLatent  # noqa: E402
from torch_utils.ops import bias_act, upfirdn2d  # noqa: E402

# compute nodes have no nvcc: R3GAN's fused bias_act uses its reference (pure torch, double-backward-safe) implementation
bias_act._init = lambda: False
upfirdn2d._init = lambda: False

OUT = X / 'gas'
REFS_GAS = X / 'refs_gas'
T_EPS = 1e-5  # VP time whose vp_sigma (<0.001) is below sigma_min, so EDMModel clamps the range to exactly [0.002, 80]
TRAIN5K = (5000000, 5000)
BUDGET_B_S = 1500.0
OFFICIAL = dict(lr=1e-3, ema=0.999, batch=8, n_iters=30000, disc_lr=1e-5, disc_type='latent_4', loss_key='loss_l1_latents', disc_weight=1)


class EDM2Model(EDMModel):
    """GAS EDMModel on the EDM2 guided denoiser: x_vp / s(t) -> D(., sigma(t), labels), each call gradient-checkpointed (as GAS SDModel)."""

    def __init__(self, config, den, device='cuda'):
        self.den = den
        self.labels = None
        super().__init__(config, device)

    def load_model(self, path):
        return self.den

    def set_condition(self, condition):
        self.labels = condition

    def forward(self, x, t, cond=None):
        return cp.checkpoint(self.model, x / self.s(t), self.sigma(t), self.labels, use_reentrant=False)


def build(ctx, nfe, loss_type):
    den = se.GuidedDenoiser(ctx['net'], ctx['gnet'], ctx['w'])
    den.img_resolution = ctx['net'].img_resolution
    model = EDM2Model(ConfigDict(dict(type='EDM', path=None, t_eps=T_EPS, conditional=True, guidance_scale=None)), den)
    sc = ConfigDict(dict(steps=nfe, order=nfe, t_eps=T_EPS, t_parametrization='mu_logit', use_theory_coef=True, guidance_scale=None,
                         loss_config=dict(loss_type=loss_type, loss_key=OFFICIAL['loss_key'], disc_weight=OFFICIAL['disc_weight'],
                                          disc_type=OFFICIAL['disc_type'], disc_lr=OFFICIAL['disc_lr'])))
    gs = GSWrapperLatent(model, sc).to('cuda')
    gs.eval()
    return gs


def student_hook(gs):
    return lambda net, noise, labels, gnet, guidance, randn_like: gs.student_sampler_fn(noise, condition=labels)[0]


def make_refs(n_per_job, part):
    """Budget-A teacher latents: same Heun-64 teacher as refs_ours, seeds 5000000+ (disjoint from eval and ours)."""
    ctx = oc.load_ctx(dino=False)
    start = TRAIN5K[0] + part * n_per_job
    seeds = list(range(start, start + n_per_job))
    refs, labs = [], []
    t0 = time.time()
    for i in range(0, len(seeds), 64):
        lat, lab = ec.sample(gi.edm_sampler, ctx['net'], ctx['gnet'], seeds[i:i + 64], ctx['w'], num_steps=oc.TEACHER_STEPS)
        refs.append(lat.float().cpu())
        labs.append(lab.argmax(1).cpu())
        print(f'refs part {part}: {i + len(lat)}/{len(seeds)} {time.time() - t0:.0f}s', flush=True)
    REFS_GAS.mkdir(parents=True, exist_ok=True)
    torch.save(dict(seeds=seeds, labels=torch.cat(labs), ref=torch.cat(refs), teacher=oc.TEACHER), REFS_GAS / f'train_part{part}.pt')
    print(json.dumps({'part': part, 'n': len(seeds), 'gen_s_per_1k': (time.time() - t0) / len(seeds) * 1000}), flush=True)


def load_teacher(ctx, budget, n):
    paths = sorted(REFS_GAS.glob('train_part*.pt')) if budget == 'A' else [oc.REFS / 'calib.pt']
    ds = [torch.load(p) for p in paths]
    seeds = sum([list(d['seeds']) for d in ds], [])[:n]
    lat = torch.cat([d['ref'] for d in ds])[:n].cuda()
    labs = torch.cat([d['labels'] for d in ds])[:n]
    noise, labels = oc.seed_inputs(ctx['net'], seeds)
    assert torch.equal(labels.argmax(1).cpu(), labs), 'teacher labels do not match the per-seed labels'
    return noise, labels, lat


def run_name(mode, budget, nfe):
    return f'{mode}_{budget}_N{nfe}'


def recipe(mode, budget):
    """(train_size, n_iters, budget_s, batch): A = official GAS recipe (GS default train_size 1400, GAS 5000), B = 25 GPU-min cap on calib 1000."""
    if budget == 'A':
        return (1400 if mode == 'gs' else 5000), OFFICIAL['n_iters'], None, OFFICIAL['batch']
    return 1000, OFFICIAL['n_iters'], BUDGET_B_S, (32 if mode == 'gsmmd' else OFFICIAL['batch'])


def save_state(ck, gs, params, opt, ema, step, train_s, done, mode, budget, nfe, n_train, bs):
    sd = dict(params=[p.detach().cpu() for p in params], opt=opt.state_dict(), ema=ema.state_dict(), step=step, train_s=train_s, done=done,
              mode=mode, budget=budget, nfe=nfe, n_train=n_train, batch=bs)
    if mode == 'gas':
        sd['disc'] = gs.adv_loss.Discriminator.state_dict()
        sd['disc_opt'] = gs.adv_loss.Opt.state_dict()
    torch.save(sd, str(ck) + '.tmp')
    os.replace(str(ck) + '.tmp', ck)


def train(mode, budget, nfe, cap_min):
    name = run_name(mode, budget, nfe)
    ck = OUT / f'{name}.pt'
    OUT.mkdir(parents=True, exist_ok=True)
    state = torch.load(ck, map_location='cpu') if ck.exists() else None
    if state is not None and state['done']:
        print(f'{name}: already done at step {state["step"]}', flush=True)
        return
    t_job = time.time()
    ctx = oc.load_ctx(dino=mode == 'gsmmd')
    gs = build(ctx, nfe, 'GAS' if mode == 'gas' else 'GS')
    params = gs.parameters()
    opt = torch.optim.Adam(params, lr=OFFICIAL['lr'])
    ema = ExponentialMovingAverage(params, decay=OFFICIAL['ema'])
    n_train, n_iters, budget_s, bs = recipe(mode, budget)
    noise, labels, lat = load_teacher(ctx, budget, n_train)
    bank = torch.load(oc.REFS / 'bank.pt')['feats'].cuda() if mode == 'gsmmd' else None
    step, train_s = 0, 0.0
    if state is not None:
        for p, v in zip(params, state['params']):
            p.data.copy_(v.cuda())
        opt.load_state_dict(state['opt'])
        ema.load_state_dict(state['ema'])
        if mode == 'gas':
            gs.adv_loss.Discriminator.load_state_dict(state['disc'])
            gs.adv_loss.Opt.load_state_dict(state['disc_opt'])
        step, train_s = state['step'], state['train_s']
    spe = n_train // bs
    print(f'{name}: start step {step} train_s {train_s:.0f} n_train {n_train} batch {bs} params {sum(p.numel() for p in params)} load {time.time() - t_job:.0f}s', flush=True)
    t0 = time.time()
    s0 = train_s

    while step < n_iters and (budget_s is None or train_s < budget_s) and time.time() - t_job < cap_min * 60:
        perm = torch.randperm(n_train, generator=torch.Generator().manual_seed(1000 + step // spe))
        idx = perm[(step % spe) * bs:(step % spe + 1) * bs].cuda()
        if mode == 'gsmmd':
            z = gs.student_sampler_fn(noise[idx], condition=labels[idx])[0]
            loss = oc.mmd2(ctx['feat'](z, grad=True), bank)
        else:
            d = gs.forward([noise[idx], torch.zeros(bs, 3, 1, 1, device='cuda'), lat[idx], labels[idx]])
            loss = d['loss_total'].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad()
        ema.update(params)
        step += 1
        train_s = s0 + time.time() - t0
        if step % 100 == 0 or step == 1:
            print(f'{name}: step {step} loss {loss.item():.5f} train_s {train_s:.0f} s/it {(time.time() - t0) / max(step - (state or {}).get("step", 0), 1):.3f}', flush=True)
        if step % 2000 == 0:
            save_state(ck, gs, params, opt, ema, step, train_s, False, mode, budget, nfe, n_train, bs)
    done = step >= n_iters or (budget_s is not None and train_s >= budget_s)
    save_state(ck, gs, params, opt, ema, step, train_s, done, mode, budget, nfe, n_train, bs)
    print(f'{name}: saved step {step} train_s {train_s:.0f} done {done}', flush=True)
    if done:
        val = torch.load(oc.REFS / 'val.pt')
        vn, vl = oc.seed_inputs(ctx['net'], list(val['seeds']))
        with ema.average_parameters(), torch.no_grad():
            z = torch.cat([gs.student_sampler_fn(vn[i:i + 32], condition=vl[i:i + 32])[0] for i in range(0, len(vn), 32)])
        ts = gs.solver.get_time_steps().detach()
        meta = dict(name=name, mode=mode, budget=budget, nfe=nfe, step=step, gpu_min=train_s / 60, n_train=n_train, batch=bs,
                    params=sum(p.numel() for p in params), val_l1=(z - val['ref'].cuda()).abs().mean().item(),
                    val_mse=(z - val['ref'].cuda()).square().mean().item(), sigmas=gs.model.sigma(ts).tolist(), t_couple=gs.t_couple.tolist())
        json.dump(meta, open(OUT / f'{name}.json', 'w'))
        print(json.dumps(meta), flush=True)


def load_student(ctx, name):
    st = torch.load(OUT / f'{name}.pt', map_location='cpu')
    if not st['done']:
        print(f'WARNING {name} training not finished: evaluating EMA at step {st["step"]} of {OFFICIAL["n_iters"]}', flush=True)
    gs = build(ctx, st['nfe'], 'GS')
    params = gs.parameters()
    ema = ExponentialMovingAverage(params, decay=OFFICIAL['ema'])
    ema.load_state_dict(st['ema'])
    ema.copy_to(params)
    return gs


def check():
    """Port check: zero-training GS = official diff-sampler DPM-Solver++(3M) (no lower-order final) on the GS init grid; timings and memory."""
    ctx = oc.load_ctx(dino=True)
    den = se.GuidedDenoiser(ctx['net'], ctx['gnet'], ctx['w'])
    noise, labels = oc.seed_inputs(ctx['net'], list(range(16)))
    for nfe in (3, 6):
        gs = build(ctx, nfe, 'GS')
        with torch.no_grad():
            z = gs.student_sampler_fn(noise, condition=labels)[0]
            t = gs.solver.get_time_steps().detach()
            sig = gs.model.sigma(t)
            refs = [se.solvers.dpm_pp_sampler(den, noise / gs.model.s(t[0]) / sig[0], class_labels=labels, num_steps=len(sig), sigma_min=0.002, sigma_max=80.0,
                                              afs=False, t_steps=sig, max_order=3, predict_x0=True, lower_order_final=False) for _ in range(2)]
        rel = ((z / gs.model.s(t[-1]) - refs[0]).norm() / refs[0].norm()).item()
        floor = ((refs[1] - refs[0]).norm() / refs[0].norm()).item()
        print(f'port nfe {nfe}: rel L2 GS-init vs diff-sampler dpm++3M {rel:.2e}; diff-sampler run-to-run floor {floor:.2e}', flush=True)
    cal = torch.load(oc.REFS / 'calib.pt')
    cn, cl = oc.seed_inputs(ctx['net'], list(cal['seeds'][:32]))
    clat = cal['ref'][:32].cuda()
    bank = torch.load(oc.REFS / 'bank.pt')['feats'].cuda()
    for mode, nfe, bs in [('gas', 3, 8), ('gas', 6, 8), ('gsmmd', 6, 32)]:
        gs = build(ctx, nfe, 'GAS' if mode == 'gas' else 'GS')
        opt = torch.optim.Adam(gs.parameters(), lr=1e-3)
        torch.cuda.reset_peak_memory_stats()
        for it in range(4):
            if it == 1:
                torch.cuda.synchronize()
                t0 = time.time()
            if mode == 'gsmmd':
                loss = oc.mmd2(ctx['feat'](gs.student_sampler_fn(cn[:bs], condition=cl[:bs])[0], grad=True), bank)
            else:
                loss = gs.forward([cn[:bs], torch.zeros(bs, 3, 1, 1, device='cuda'), clat[:bs], cl[:bs]])['loss_total'].mean()
            loss.backward()
            opt.step()
            opt.zero_grad()
        torch.cuda.synchronize()
        print(f'train {mode} nfe {nfe} batch {bs}: {(time.time() - t0) / 3:.3f} s/it peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB loss {loss.item():.4f}', flush=True)
    gs = build(ctx, 6, 'GS')
    stats = ec.StreamStats()
    seeds = list(range(64))
    torch.cuda.synchronize()
    a = time.time()
    lat, _ = ec.sample(student_hook(gs), ctx['net'], ctx['gnet'], seeds, ctx['w'])
    torch.cuda.synchronize()
    b = time.time()
    imgs = ec.decode(ctx['encoder'], lat)
    torch.cuda.synchronize()
    c = time.time()
    stats.update(imgs)
    torch.cuda.synchronize()
    print(f'eval nfe 6: sample {(b - a) / 64 * 1000:.1f} decode {(c - b) / 64 * 1000:.1f} feat {(time.time() - c) / 64 * 1000:.1f} s/1k', flush=True)


def run_shard(name, shard, nshards, num_images, batch=64):
    per = num_images // nshards
    seeds = list(range(shard * per, (shard + 1) * per))
    out = X / 'feats' / f'gas_{name}_shard{shard}.npz'
    if out.exists():
        print(f'{out} exists', flush=True)
        return
    t0 = time.time()
    ctx = oc.load_ctx(dino=False)
    gs = load_student(ctx, name)
    hook = student_hook(gs)
    stats = ec.StreamStats()
    for i in range(0, len(seeds), batch):
        lat, _ = ec.sample(hook, ctx['net'], ctx['gnet'], seeds[i:i + batch], ctx['w'])
        stats.update(ec.decode(ctx['encoder'], lat))
        if (i // batch) % 20 == 0:
            print(f'{name} shard {shard}: {stats.n}/{len(seeds)} {time.time() - t0:.0f}s', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    stats.save(str(out) + '.tmp.npz')
    os.replace(str(out) + '.tmp.npz', out)
    print(json.dumps({'name': name, 'shard': shard, 'n': len(seeds), 'total_s': time.time() - t0}), flush=True)
    feats = [X / 'feats' / f'gas_{name}_shard{i}.npz' for i in range(nshards)]
    if not all(f.exists() for f in feats):
        return
    try:
        os.mkdir(X / 'feats' / f'gas_{name}_merge.lock')
    except FileExistsError:
        return
    merge(name, feats)


def merge(name, feats):
    meta = json.load(open(OUT / f'{name}.json'))
    stats = ec.merge_shards(feats)
    res = ec.metrics(stats)
    mode, budget, nfe = meta['mode'], meta['budget'], meta['nfe']
    teacher = (f'Heun-64 (127 NFE) x {meta["n_train"]} (seeds 5000000+, refs_gas, {meta["n_train"] * 127} teacher NFE)' if budget == 'A'
               else f'Heun-64 (127 NFE) x 1000 = refs_ours calib (shared with ours)')
    obj = {'gs': 'L1 latents (GS)', 'gas': 'L1 latents + R3GAN latent_4 relativistic adversarial (GAS)', 'gsmmd': 'ours MMD-only (DINOv2-B/14 decode, bank 2000)'}[mode]
    row = dict(method=f'{mode}_{budget}_N{nfe}', nfe=nfe, fid=float(res['fid']), fd_dinov2=float(res['fd_dinov2']), n=stats['num_images'],
               seeds='0-%d' % (stats['num_images'] - 1), schedule='learned (GS stick-breaking VP time + t_couple), init time-uniform DPM-Solver++(3M) theory coefs',
               source='official (3145tttt/GAS, EDM2 guided-denoiser adapter)' if mode != 'gsmmd' else 'GS family (official) + ours MMD objective',
               preset=se.PRESET, gpu_min=meta['gpu_min'], iters=meta['step'],
               notes=f'budget {budget}; objective {obj}; teacher {teacher}; batch {meta["batch"]}, train_size {meta["n_train"]}, lr 1e-3, EMA 0.999; '
                     f'{meta["params"]} params; val L1 {meta["val_l1"]:.4f}; NFE = guided denoiser calls (2 forwards each), no AFS',
               code='scripts/gas_edm2.py (GAS GSWrapperLatent/GeneralizedSolver/R3GAN, model adapter only)')
    with open(X / 'results.jsonl', 'a') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)
    shards = [np.load(f) for f in feats]
    np.savez(X / 'feats' / f'gas_{name}_merged.npz', **{k: sum(s[k] for s in shards) for k in shards[0].files})
    for f in feats:
        os.remove(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['refs', 'check', 'train', 'shard'])
    p.add_argument('--mode', choices=['gs', 'gas', 'gsmmd'])
    p.add_argument('--budget', choices=['A', 'B'])
    p.add_argument('--nfe', type=int)
    p.add_argument('--cap-min', type=float, default=27.0)
    p.add_argument('--part', type=int, default=0)
    p.add_argument('--n-per-job', type=int, default=5000)
    p.add_argument('--name')
    p.add_argument('--shards', default='0')
    p.add_argument('--nshards', type=int, default=1)
    p.add_argument('--num-images', type=int, default=50000)
    a = p.parse_args()
    if a.cmd == 'refs':
        check()
        make_refs(a.n_per_job, a.part)
    elif a.cmd == 'check':
        check()
    elif a.cmd == 'train':
        train(a.mode, a.budget, a.nfe, a.cap_min)
    else:
        for s in a.shards.split(','):
            run_shard(a.name, int(s), a.nshards, a.num_images)


if __name__ == '__main__':
    main()
