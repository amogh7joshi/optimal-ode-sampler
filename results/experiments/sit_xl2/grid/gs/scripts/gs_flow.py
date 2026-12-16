"""GS (official 3145tttt/GAS GeneralizedSolver + GSWrapperLatent, edm_cifar/vendor/b2/GAS) on the flow velocity models SiT-XL/2 g1375c4 and FlowDCN-XL (CFG 1.375, all 4 ch).
Adapter only at the model interface (as edm2_img512/scripts/gas_edm2.py): flow t (0 noise, 1 data) <-> EDM sigma = (1-t)/t, x_edm = x_t / t, D(x_edm, sigma) = x_t + (1-t) v(x_t, t).
Official GS recipe: L1 latents, Adam lr 1e-3, batch 8, 30k iters, EMA 0.999, clip 1.0, init time-uniform DPM-Solver++(3M) theory coefs; scored = final EMA.
Teacher = the refs ours uses on that model (dopri5 tol 1e-5, 1000 calib samples).
CLI: gate (init-equivalence + s/iter; submits train + eval only if the full recipe fits the freeze), train, gen (one 10k ADM shard; the last shard scores)."""
import argparse
import datetime
import json
import math
import os
import shlex
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path('/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments')
R = ROOT / '.'
for p in ('sit_xl2/scripts', 'sit_xl2/protocol_audit/scripts', 'sit_xl2/adm_eval/scripts', 'flowdcn/scripts'):
    sys.path.insert(0, str(R / p))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.utils.checkpoint as cp  # noqa: E402

import flowdcn_common as fc  # noqa: E402
import sit_common as sc  # noqa: E402
from audit_common import inception_feats  # noqa: E402

GAS = R / 'edm_cifar' / 'vendor' / 'b2' / 'GAS'
DS = R / 'edm_cifar' / 'vendor' / 'b2' / 'diff-sampler' / 'diff-solvers-main'
sys.path.append(str(GAS.parent / 'pylib'))
sys.path.insert(0, str(DS))
# FlowDCN's own 'src' is already imported above; the GAS 'src' package is registered explicitly so later 'src.gas' / 'src.ldm' imports resolve to GAS
src_pkg = types.ModuleType('src')
src_pkg.__path__ = [str(GAS / 'src')]
sys.modules['src'] = src_pkg

import solvers  # noqa: E402
import torch_utils  # noqa: E402
import solver_utils  # noqa: E402
# R3GAN (imported by gs_wrapper) needs torch_utils.ops from the GAS tree
torch_utils.__path__.append(str(GAS / 'torch_utils'))
from ml_collections import ConfigDict  # noqa: E402
from torch_ema import ExponentialMovingAverage  # noqa: E402
from src.gas.base_model import EDMModel  # noqa: E402
from src.gas.gs_wrapper import GSWrapperLatent  # noqa: E402
from torch_utils.ops import bias_act, upfirdn2d  # noqa: E402

# the official DPM-Solver++ clamps x0 to the [-1,1] pixel range; latents are not, so disable it (as solvers_edm2.py)
solvers.dynamic_thresholding_fn = lambda x0: x0
solver_utils.dynamic_thresholding_fn = lambda x0: x0
# compute nodes have no nvcc: R3GAN ops use their pure-torch reference path (unused by GS, imported only)
bias_act._init = lambda: False
upfirdn2d._init = lambda: False

T_EPS = 1e-5
# flow t=0 is EDM sigma=inf; GAS's VP default caps sigma_max at 152 (t0=1/153), whose dropped [0, t0] segment alone leaves rel L2 0.13 vs the t=0 teacher
SIGMA_MAX = 1e4
OFFICIAL = dict(lr=1e-3, ema=0.999, batch=8, n_iters=30000, loss_key='loss_l1_latents')
FREEZE = datetime.datetime(2026, 12, 10, 15, 30, tzinfo=datetime.timezone.utc)
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python'
MODELS = dict(
    sit=dict(out=R / 'sit_xl2' / 'grid' / 'gs', bench=R / 'sit_xl2' / 'bench', calib=R / 'sit_xl2/controlled/refs_calib_g1375c4.pt',
             val=R / 'sit_xl2/controlled/refs_val_g1375c4.pt', label='SiT-XL/2 g1375c4'),
    fdcn=dict(out=R / 'flowdcn' / 'grid' / 'gs', bench=R / 'flowdcn' / 'bench', calib=R / 'flowdcn/controlled/refs_calib.pt',
              val=R / 'flowdcn/controlled/refs_val.pt', label='FlowDCN-XL-2M'),
)


class FlowDenoiser:
    """EDM data-prediction interface (x_edm, sigma, labels) -> x0 over the guided velocity of a flow model (t=0 noise, t=1 data)."""

    def __init__(self, model):
        self.kind = model
        self.net = sc.load_model() if model == 'sit' else fc.load_model()
        self.img_resolution = 32
        self.sigma_min = 0.002
        self.sigma_max = float('inf')

    def __call__(self, x, sigma, class_labels):
        s = torch.as_tensor(sigma, dtype=torch.float32, device=x.device).reshape(-1)[0]
        t = 1.0 / (1.0 + s)
        xt = x * t
        v = sc.velocity(self.net, xt, t, class_labels) if self.kind == "sit" else fc.velocity(self.net, xt, t, class_labels)
        return xt + (1.0 - t) * v


class FlowModel(EDMModel):
    """GAS EDMModel on the flow denoiser: x_vp / s(t) -> D(., sigma(t), labels), each call gradient-checkpointed (as gas_edm2.EDM2Model)."""

    def __init__(self, config, den, device='cuda'):
        self.den = den
        self.labels = None
        super().__init__(config, device)

    def load_model(self, path):
        return self.den

    def setup_net_params(self):
        sigma_min, sigma_max = self.model.sigma_min, SIGMA_MAX
        self.vp_beta_d = 2 * (np.log(sigma_min ** 2 + 1) / self.t_eps - np.log(sigma_max ** 2 + 1)) / (self.t_eps - 1)
        self.vp_beta_min = np.log(sigma_max ** 2 + 1) - 0.5 * self.vp_beta_d
        self.sigma = lambda t: (np.e ** (0.5 * self.vp_beta_d * (t ** 2) + self.vp_beta_min * t) - 1) ** 0.5
        self.s = lambda t: 1 / (1 + self.sigma(t) ** 2).sqrt()

    def set_condition(self, condition):
        self.labels = condition

    def forward(self, x, t, cond=None):
        return cp.checkpoint(self.model, x / self.s(t), self.sigma(t), self.labels, use_reentrant=False)


def build(den, nfe):
    model = FlowModel(ConfigDict(dict(type='EDM', path=None, t_eps=T_EPS, conditional=True, guidance_scale=None)), den)
    cfg = ConfigDict(dict(steps=nfe, order=nfe, t_eps=T_EPS, t_parametrization='mu_logit', use_theory_coef=True, guidance_scale=None,
                          loss_config=dict(loss_type='GS', loss_key=OFFICIAL['loss_key'], disc_weight=1, disc_type='latent_4', disc_lr=1e-5)))
    gs = GSWrapperLatent(model, cfg).to('cuda')
    gs.eval()
    return gs


def sample(gs, noise, y):
    z = gs.student_sampler_fn(noise, condition=y)[0]
    return z / gs.model.s(gs.solver.get_time_steps()[-1])


def dpm3m(den, gs, noise, y, sig, lower_order_final=False):
    return solvers.dpm_pp_sampler(den, noise / gs.model.s(gs.solver.get_time_steps()[0]) / sig[0], class_labels=y, num_steps=len(sig), sigma_min=0.002,
                                  sigma_max=float(sig[0]), afs=False, t_steps=sig, max_order=3, predict_x0=True, lower_order_final=lower_order_final)


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def load_refs(path, key):
    d = torch.load(path, map_location='cpu', weights_only=False)[key]
    return d['noise'].cuda(), d['y'].cuda(), d['ref'].cuda()


def name_of(model, nfe):
    return f'grid_gs_{model}_N{nfe}'


def gate(model, nfe):
    """Init-equivalence (zero-training GS == official diff-sampler DPM-Solver++(3M) on the GS init grid), adapter check vs the dopri5 teacher, s/iter; then submit if it fits."""
    m = MODELS[model]
    t_job = time.time()
    den = FlowDenoiser(model)
    noise, y, ref = load_refs(m['calib'], 'calib')
    n8, y8, r8 = noise[:16], y[:16], ref[:16]
    out = dict(model=model, nfe=nfe)
    with torch.no_grad():
        gs = build(den, nfe)
        sig = gs.model.sigma(gs.solver.get_time_steps().detach())
        z = sample(gs, n8, y8)
        d1, d2 = dpm3m(den, gs, n8, y8, sig), dpm3m(den, gs, n8, y8, sig)
        eul = solvers.euler_sampler(den, n8 / gs.model.s(gs.solver.get_time_steps()[0]) / sig[0], class_labels=y8, num_steps=len(sig), sigma_min=0.002,
                                    sigma_max=float(sig[0]), afs=False, t_steps=sig)
        gs32 = build(den, 32)
        sig32 = gs32.model.sigma(gs32.solver.get_time_steps().detach())
        # lower-order final: full 3M on the GS grid's last step (h ratio ~8) extrapolates to rel 0.5-0.75 by itself
        fine = dpm3m(den, gs32, n8, y8, sig32, lower_order_final=True)
    out.update(rel_gsinit_vs_dpm3m=rel(z, d1), floor_dpm3m=rel(d2, d1), rel_euler_vs_dpm3m=rel(eul, d1), rel_dpm3m32_vs_teacher=rel(fine, r8),
               rel_gsinit_vs_teacher=rel(z, r8), sigmas=sig.tolist())
    out.update(dpm3m32_threshold=0.1, rel_heun256_flow_vs_teacher_sit=0.0045,
               dpm3m32_threshold_reason='adapter verified by Heun-256 rel 0.0045; 32-step residual is time-stepping error over [0.002, 1e4]')
    out['pass'] = bool(out['rel_gsinit_vs_dpm3m'] < 1e-2 and out['rel_gsinit_vs_dpm3m'] < 0.1 * out['rel_euler_vs_dpm3m'] and out['rel_dpm3m32_vs_teacher'] < 0.1)
    print(json.dumps(out), flush=True)
    gs = build(den, nfe)
    params = gs.parameters()
    opt = torch.optim.Adam(params, lr=OFFICIAL['lr'])
    bs = OFFICIAL['batch']
    torch.cuda.reset_peak_memory_stats()
    times = []
    for it in range(6):
        torch.cuda.synchronize()
        a = time.time()
        idx = torch.arange(it * bs, (it + 1) * bs, device='cuda')
        loss = gs.forward([noise[idx], torch.zeros(bs, 3, 1, 1, device='cuda'), ref[idx], y[idx]])['loss_total'].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad()
        torch.cuda.synchronize()
        times.append(time.time() - a)
    s_it = float(np.mean(times[1:]))
    out.update(s_per_iter=s_it, peak_gib=torch.cuda.max_memory_allocated() / 2**30, load_s=time.time() - t_job)
    decide(model, nfe, out)


def eval_wall_min(nfe):
    return int((1.3 * (465 + 27 * (nfe - 3)) + 120 + 59) / 60) + 15


def decide(model, nfe, out):
    m = MODELS[model]
    now = datetime.datetime.now(datetime.timezone.utc)
    left_min = (FREEZE - now).total_seconds() / 60
    train_min = math.ceil((OFFICIAL['n_iters'] * out['s_per_iter'] * 1.10 + 600) / 60)
    ev_min = eval_wall_min(nfe)
    out.update(now=now.isoformat(), minutes_to_freeze=left_min, train_wall_min=train_min, eval_wall_min=ev_min, need_min=train_min + ev_min + 10)
    out['fits'] = bool(out['pass'] and out['need_min'] <= left_min)
    name = name_of(model, nfe)
    if out['fits']:
        script = m['out'] / 'scripts' / f'submit_{name}.sh'
        lines = ['#!/bin/bash', '# written by the gate; submits the full GS recipe (train, then 5 eval shards afterok), deadlines = freeze',
                 'TR=$(' + sbatch_cmd(m['out'], f'tr_{name}', train_min, f'train --model {model} --nfe {nfe} --cap-min {train_min - 3}', None, ev_min + 2) + ')']
        lines += [f'E{s}=$(' + sbatch_cmd(m['out'], f'ev_{name}_s{s}', ev_min, f'gen --model {model} --nfe {nfe} --shard {s}', '$TR', 1) + ')' for s in range(5)]
        lines.append('echo $TR $E0 $E1 $E2 $E3 $E4')
        script.write_text('\n'.join(lines) + '\n')
        env = {k: v for k, v in os.environ.items() if not k.startswith(('SLURM_', 'SBATCH_', 'SRUN_'))}
        res = subprocess.run(['bash', str(script)], capture_output=True, text=True, env=env)
        ids = res.stdout.split()
        if res.returncode == 0 and len(ids) == 6:
            out['jobs'] = dict(train=ids[0], eval=ids[1:])
            status = f'launched: train {ids[0]} ({train_min} min), eval {" ".join(ids[1:])} ({ev_min} min each), deadline 15:30Z'
        else:
            status = f'fits but in-job sbatch failed ({res.stderr.strip()[-300:]}); run: bash {script}'
    elif not out['pass']:
        status = 'not run: gate failed'
    else:
        status = f'not run: full recipe does not fit (needs {out["need_min"]} min, {left_min:.0f} min to 15:30Z)'
    out['status'] = status
    json.dump(out, open(m['out'] / f'gate_N{nfe}.json', 'w'), indent=1)
    with open(m['out'] / 'jobs.txt', 'a') as f:
        f.write(f'{name} gate {os.environ.get("SLURM_JOB_ID")} s/iter {out["s_per_iter"]:.3f} pass {out["pass"]} -> {status}\n')
    print(status, flush=True)


def sbatch_cmd(out, job, minutes, cmd, dep, margin_min):
    """One sbatch line; --deadline = freeze minus margin_min, in the cluster's local time."""
    log = out / 'logs' / f'{job}.log'
    dl = (FREEZE - datetime.timedelta(minutes=margin_min)).astimezone().strftime('%Y-%m-%dT%H:%M:%S')
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=64G', '--cpus-per-task=8', f'--time={minutes}', f'--job-name={job}', f'--output={log}', f'--error={log}',
            '--gres=gpu:1', '--exclude=tiger-g06c1g4']
    wrap = (f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SIT_GUIDANCE=g1375c4 && '
            f'{PY} -I -u {Path(__file__).resolve()} {cmd}')
    dep_arg = f' --dependency=afterok:{dep}' if dep else ''
    return shlex.join(args) + dep_arg + ' --wrap ' + shlex.quote(wrap)


def save_state(ck, params, opt, ema, step, train_s, done, nfe):
    sd = dict(params=[p.detach().cpu() for p in params], opt=opt.state_dict(), ema=ema.state_dict(), step=step, train_s=train_s, done=done, nfe=nfe)
    torch.save(sd, str(ck) + '.tmp')
    os.replace(str(ck) + '.tmp', ck)


def train(model, nfe, cap_min):
    m = MODELS[model]
    name = name_of(model, nfe)
    ck = m['out'] / 'ckpt' / f'{name}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    state = torch.load(ck, map_location='cpu') if ck.exists() else None
    if state is not None and state['done']:
        print(f'{name}: already done at step {state["step"]}', flush=True)
        return
    t_job = time.time()
    den = FlowDenoiser(model)
    gs = build(den, nfe)
    params = gs.parameters()
    opt = torch.optim.Adam(params, lr=OFFICIAL['lr'])
    ema = ExponentialMovingAverage(params, decay=OFFICIAL['ema'])
    noise, y, lat = load_refs(m['calib'], 'calib')
    n_train, n_iters, bs = len(noise), OFFICIAL['n_iters'], OFFICIAL['batch']
    step, train_s = 0, 0.0
    if state is not None:
        for p, v in zip(params, state['params']):
            p.data.copy_(v.cuda())
        opt.load_state_dict(state['opt'])
        ema.load_state_dict(state['ema'])
        step, train_s = state['step'], state['train_s']
    spe = n_train // bs
    step0 = step
    print(f'{name}: start step {step} n_train {n_train} batch {bs} params {sum(p.numel() for p in params)} load {time.time() - t_job:.0f}s', flush=True)
    t0 = time.time()
    s0 = train_s
    while step < n_iters and time.time() - t_job < cap_min * 60:
        perm = torch.randperm(n_train, generator=torch.Generator().manual_seed(1000 + step // spe))
        idx = perm[(step % spe) * bs:(step % spe + 1) * bs].cuda()
        loss = gs.forward([noise[idx], torch.zeros(bs, 3, 1, 1, device='cuda'), lat[idx], y[idx]])['loss_total'].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad()
        ema.update(params)
        step += 1
        train_s = s0 + time.time() - t0
        if step % 100 == 0 or step == step0 + 1:
            print(f'{name}: step {step} loss {loss.item():.5f} train_s {train_s:.0f} s/it {(time.time() - t0) / (step - step0):.3f}', flush=True)
        if step % 2000 == 0:
            save_state(ck, params, opt, ema, step, train_s, False, nfe)
    done = step >= n_iters
    save_state(ck, params, opt, ema, step, train_s, done, nfe)
    print(f'{name}: saved step {step} train_s {train_s:.0f} done {done}', flush=True)
    if not done:
        sys.exit(f'{name}: not finished ({step}/{n_iters}); eval must not run on a partial GS')
    vn, vy, vref = load_refs(m['val'], 'val')
    with ema.average_parameters(), torch.no_grad():
        z = torch.cat([sample(gs, vn[i:i + 50], vy[i:i + 50]) for i in range(0, len(vn), 50)])
    meta = dict(name=name, model=m['label'], nfe=nfe, step=step, gpu_min=train_s / 60, n_train=n_train, batch=bs, params=sum(p.numel() for p in params),
                val_l1=(z - vref).abs().mean().item(), val_rel_l2=rel(z, vref), sigmas=gs.model.sigma(gs.solver.get_time_steps().detach()).tolist())
    json.dump(meta, open(m['out'] / f'{name}.json', 'w'), indent=1)
    print(json.dumps(meta), flush=True)


def gen(model, nfe, shard, batch=125):
    m = MODELS[model]
    name = name_of(model, nfe)
    st = torch.load(m['out'] / 'ckpt' / f'{name}.pt', map_location='cpu')
    assert st['done'], f'{name}: training not finished; no partial-GS eval'
    den = FlowDenoiser(model)
    gs = build(den, nfe)
    ema = ExponentialMovingAverage(gs.parameters(), decay=OFFICIAL['ema'])
    ema.load_state_dict(st['ema'])
    ema.copy_to(gs.parameters())
    noise, y = sc.make_pairs(20, 50000, balanced=True)
    noise, y = noise[10000 * shard:10000 * (shard + 1)], y[10000 * shard:10000 * (shard + 1)]
    t0 = time.time()
    with torch.no_grad():
        z = torch.cat([sample(gs, noise[i:i + batch].cuda(), y[i:i + batch].cuda()).cpu() for i in range(0, len(noise), batch)])
    print(f'{name} shard {shard}: sampled {time.time() - t0:.0f}s', flush=True)
    del den, gs
    torch.cuda.empty_cache()
    imgs = sc.decode(sc.load_vae(), z)
    tag = f'{name}_cfg1.375ch4_shard{shard}.npz'
    pool, logits = inception_feats(imgs)
    np.savez(m['bench'] / 'feats' / tag, pool=pool, logits=logits)
    from adm_common import adm_activations, make_evaluator  # TF is imported only in the gen jobs, as gen_arm.py
    ev = make_evaluator()
    adm_pool, adm_spatial, adm_probs = adm_activations(ev, imgs.permute(0, 2, 3, 1).numpy())
    np.savez(m['bench'] / 'feats_adm' / tag, pool=adm_pool, spatial=adm_spatial, probs=adm_probs)
    print(f'done {tag} {time.time() - t0:.0f}s', flush=True)
    files = [m['bench'] / 'feats_adm' / f'{name}_cfg1.375ch4_shard{s}.npz' for s in range(5)]
    if not all(f.exists() for f in files):
        return
    try:
        os.mkdir(m['out'] / f'{name}_score.lock')
    except FileExistsError:
        return
    score(model, nfe, ev, files)


def score(model, nfe, ev, files):
    """Official ADM metrics, same formulas and reference as sit_xl2/adm_eval/scripts/score_adm.py."""
    from adm_common import ADM_DIR, evaluator  # TF only in the gen jobs
    m = MODELS[model]
    name = name_of(model, nfe)
    z = np.load(sc.ADM)
    ref_pool = np.load(f'{ADM_DIR}/ref_acts.npz')['pool']
    ref_fid, ref_sfid = evaluator.FIDStatistics(z['mu'], z['sigma']), evaluator.FIDStatistics(z['mu_s'], z['sigma_s'])
    zs = [np.load(f) for f in files]
    pool, spatial = (np.concatenate([q[k] for q in zs]) for k in ('pool', 'spatial'))
    prec, rec = ev.compute_prec_recall(ref_pool, pool)
    meta = json.load(open(m['out'] / f'{name}.json'))
    row = dict(method='GS', model=m['label'], nfe=nfe, fid=float(evaluator.FIDStatistics(pool.mean(0), np.cov(pool, rowvar=False)).frechet_distance(ref_fid)),
               sfid=float(evaluator.FIDStatistics(spatial.mean(0), np.cov(spatial, rowvar=False)).frechet_distance(ref_sfid)),
               IS=float(ev.compute_inception_score(pool)), precision=float(prec), recall=float(rec), n=len(pool), seeds='50k balanced set, noise seed 20 (gen_arm --adm)',
               iterate='final EMA 0.999 (official GS)', iters=meta['step'], gpu_min=meta['gpu_min'], train_seed=1, val_rel_l2=meta['val_rel_l2'],
               code='sit_xl2/grid/gs/scripts/gs_flow.py (GAS GSWrapperLatent/GeneralizedSolver, flow-denoiser adapter only)',
               notes=f'official GS recipe (L1 latents, lr 1e-3, batch 8, 30k iters, EMA 0.999); teacher = dopri5 tol 1e-5 refs ({meta["n_train"]} calib, same refs as ours; '
                     f'official default train_size 1400); NFE = guided velocity calls; sigma range [0.002, 1e4] (GAS VP grid with sigma_max raised from 152 so the flow starts near t=0)')
    with open(m['out'] / 'results.jsonl', 'a') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['gate', 'train', 'gen'])
    p.add_argument('--model', choices=list(MODELS))
    p.add_argument('--nfe', type=int)
    p.add_argument('--cap-min', type=float, default=600.0)
    p.add_argument('--shard', type=int, default=0)
    a = p.parse_args()
    assert sc.GUIDANCE == 'g1375c4', 'run with SIT_GUIDANCE=g1375c4'
    if a.cmd == 'gate':
        gate(a.model, a.nfe)
    elif a.cmd == 'train':
        train(a.model, a.nfe, a.cap_min)
    else:
        gen(a.model, a.nfe, a.shard)


if __name__ == '__main__':
    main()
