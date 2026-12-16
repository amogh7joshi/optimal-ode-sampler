"""EDM2-S ImageNet-512 port of the optimal-control Adams-form solver (edm_cifar/scripts/oc_edm.py) on the guided latent denoiser D = gnet + w (net - gnet).
x_{k+1} = (s_{k+1}/s_k) x_k + (1 - s_{k+1}/s_k) sum_j w_kj D_j, D_j = D(x_j, s_j exp(xi_j)); log sigma 80 -> 0.002 in softmax increments; C ours3 (last 2 previous D).
CLI: refs (teacher latents), shard (streamed 50k eval shard of a control), merge (X/results.jsonl row)."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edm2_common as ec  # noqa: E402
import generate_images as gi  # noqa: E402

X = ec.X
CONTROLS = X / 'controls'
PRESET = os.environ.get('EDM2_PRESET', 'edm2-img512-s-guid-fid')
NOGUID = PRESET == 'edm2-img512-s-fid'
CONTROLS = X / 'noguid' / 'controls' if NOGUID else CONTROLS
REFS = X / 'noguid' / 'refs' if NOGUID else X / 'refs_ours'
SIGMA_MAX, SIGMA_MIN, RHO = 80.0, 0.002, 7.0
LOG_MAX, LOG_MIN = math.log(SIGMA_MAX), math.log(SIGMA_MIN)
SPLITS = dict(calib=(1000000, 1000), val=(2000000, 256), test=(3000000, 1000), bank=(4000000, 2000))
TEACHER_STEPS = 64
TEACHER = 'EDM2 Heun 64 steps (127 NFE), rho 7, sigma_N = 0, fp32 (NVlabs/edm2 generate_images.edm_sampler), guid-fid'
TEACHER_NFE = 127
GUIDANCE_NOTE = 'guid-fid (net s-2147483-0.025, gnet xs-uncond-2147483-0.025, w 1.40); NFE = guided denoiser calls, each = net + gnet forward'
if NOGUID:
    TEACHER = TEACHER.replace('guid-fid', 'edm2-img512-s-fid unguided')
    GUIDANCE_NOTE = 'guidance OFF: preset edm2-img512-s-fid (net s-2147483-0.130, no gnet); NFE = denoiser calls, each = 1 net forward'
DINO_HUB = os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov2_main')
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


def seed_inputs(net, seeds, device='cuda'):
    """Per-seed noise and one-hot labels, identical to edm2_common.sample / generate_images.py."""
    rnd = gi.StackedRandomGenerator(device, seeds)
    noise = rnd.randn([len(seeds), net.img_channels, net.img_resolution, net.img_resolution], device=device)
    labels = torch.eye(net.label_dim, device=device)[rnd.randint(net.label_dim, size=[len(seeds)], device=device)]
    return noise, labels


def guided(net, gnet, w, x, s, labels):
    d = net(x, s, labels).to(torch.float32)
    if gnet is None:
        return d
    return gnet(x, s, labels).to(torch.float32).lerp(d, w)


def rho_sigmas(n):
    i = np.arange(n + 1)
    return (SIGMA_MAX ** (1 / RHO) + i / n * (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO


def mask(n, device='cuda'):
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            if i - j <= 2:
                m[i, j] = 1.0
    return torch.tensor(m, dtype=torch.float32, device=device)


def sigmas_from_w(w):
    frac = torch.cumsum(torch.softmax(w, 0), 0)
    logs = torch.cat([torch.full((1,), LOG_MAX, dtype=w.dtype, device=w.device), LOG_MAX + frac * (LOG_MIN - LOG_MAX)])
    return logs.exp()


def init_params(init, n):
    """(w0, C0, xi0) for init ddim (EDM rho-7 grid, C = 0 = Euler/DDIM) or ctl:<control name>."""
    if init.startswith('ctl:'):
        p = json.load(open(CONTROLS / f'{init[4:]}.json'))
        assert p['n'] == n
        return np.log(np.array(p['dt'])), np.array(p['C']), np.array(p['xi']) if p.get('xi') is not None else np.zeros(n)
    if init != 'ddim':
        raise ValueError(init)
    h = -np.diff(np.log(rho_sigmas(n)))
    return np.log(h / h.sum()), np.zeros((n, n)), np.zeros(n)


def step_w(w, i):
    """Guidance weight of step i: a scalar, or entry i of a per-step weight vector (learned CFG control)."""
    return w[i] if torch.is_tensor(w) and w.dim() == 1 else w


def rollout(net, gnet, w, noise, labels, sig, C, xi=None, grad=False, traj=None):
    """Unit-normal noise -> latents at sigma_N = 0.002 (C = 0, xi = None: Euler = DDIM on the sig grid); traj (list) collects (x_k, D_k) per step."""
    x = noise * sig[0]
    ds = []
    for i in range(len(sig) - 1):
        s = sig[i] if xi is None else sig[i] * xi[i].exp()
        ds.append(checkpoint(guided, net, gnet, step_w(w, i), x, s, labels, use_reentrant=False) if grad else guided(net, gnet, step_w(w, i), x, s, labels))
        if traj is not None:
            traj.append((x, ds[-1]))
        wts = torch.cat([C[i, :i], (1.0 - C[i, :i].sum()).view(1)])
        dhat = sum(wts[j] * ds[j] for j in range(i + 1))
        r = sig[i + 1] / sig[i]
        x = r * x + (1.0 - r) * dhat
    return x


def euler_reference(net, gnet, w, noise, labels, n):
    """Independent x-space Euler on the EDM rho-7 grid to 0.002 (diff-sampler euler convention), for the DDIM-control check."""
    t = torch.tensor(rho_sigmas(n), dtype=torch.float32, device=noise.device)
    x = noise * t[0]
    for i in range(n):
        x = x + (t[i + 1] - t[i]) * (x - guided(net, gnet, w, x, t[i], labels)) / t[i]
    return x


def mmd2(a, b):
    """Unbiased squared MMD with the KID kernel (a.b / d + 1)^3 (same as edm_cifar design_edm.py)."""
    d = a.shape[1]
    kaa = (a @ a.T / d + 1) ** 3
    kbb = (b @ b.T / d + 1) ** 3
    kab = (a @ b.T / d + 1) ** 3
    n, m = len(a), len(b)
    return (kaa.sum() - kaa.diagonal().sum()) / (n * (n - 1)) + (kbb.sum() - kbb.diagonal().sum()) / (m * (m - 1)) - 2 * kab.mean()


def mmd3n(a, b):
    """Unbiased squared MMD with the unscaled cubic kernel (a.b + 1)^3, float64 accumulation."""
    a, b = a.double(), b.double()
    kaa, kbb, kab = (a @ a.T + 1) ** 3, (b @ b.T + 1) ** 3, (a @ b.T + 1) ** 3
    n, m = len(a), len(b)
    return (kaa.sum() - kaa.diagonal().sum()) / (n * (n - 1)) + (kbb.sum() - kbb.diagonal().sum()) / (m * (m - 1)) - 2 * kab.mean()


def load_dino(device='cuda'):
    torch.hub.set_dir(os.path.expanduser('~/.cache/torch/hub'))
    dino = torch.hub.load(DINO_HUB, 'dinov2_vitb14', source='local', pretrained=True).to(device).eval()
    for p in dino.parameters():
        p.requires_grad_(False)
    return dino


def decode_feats(vae, dino, scale, bias, z, patch=False):
    """Final latents -> VAE-decoded 512 images in [0, 1] -> 224 bicubic antialiased, ImageNet norm -> L2-normalised DINOv2-B/14 CLS (patch: [CLS ; mean patch token], each half L2-normalised)."""
    img = vae.decode((z - bias) / scale)['sample'].clamp(0, 1)
    img = F.interpolate(img, size=(224, 224), mode='bicubic', antialias=True, align_corners=False)
    img = (img - MEAN.to(img.device)) / STD.to(img.device)
    if patch:
        out = dino.forward_features(img)
        return torch.cat([F.normalize(out['x_norm_clstoken'].float(), dim=-1), F.normalize(out['x_norm_patchtokens'].float().mean(1), dim=-1)], dim=-1)
    return F.normalize(dino(img).float(), dim=-1)


class Featurizer:
    """Differentiable decode-through DINOv2 features; grad path checkpoints each chunk (decode + DINO recomputed in backward)."""

    def __init__(self, encoder, dino, device='cuda'):
        self.vae = encoder._vae
        for p in self.vae.parameters():
            p.requires_grad_(False)
        self.dino = dino
        self.scale = torch.tensor(encoder.scale, device=device).view(1, -1, 1, 1)
        self.bias = torch.tensor(encoder.bias, device=device).view(1, -1, 1, 1)

    def __call__(self, z, grad=False, chunk=2, patch=False):
        kw = dict(patch=True) if patch else {}
        if grad:
            return torch.cat([checkpoint(decode_feats, self.vae, self.dino, self.scale, self.bias, z[i:i + chunk], use_reentrant=False, **kw)
                              for i in range(0, len(z), chunk)])
        with torch.no_grad():
            return torch.cat([decode_feats(self.vae, self.dino, self.scale, self.bias, z[i:i + 16], **kw) for i in range(0, len(z), 16)])


def load_ctx(device='cuda', dino=True):
    """Frozen guided nets (guid-fid), VAE encoder and the decode-through featurizer."""
    dn = load_dino(device) if dino else None
    net, gnet, encoder, guidance = ec.load_nets(PRESET, device)
    for p in list(net.parameters()) + (list(gnet.parameters()) if gnet is not None else []):
        p.requires_grad_(False)
    return dict(net=net, gnet=gnet, w=guidance, encoder=encoder, feat=Featurizer(encoder, dn, device) if dino else None)


def make_refs(ctx, split, out_dir, n=None, steps=TEACHER_STEPS, batch=64):
    """Teacher latents (+ bank DINOv2 features) for a seed split; noise/labels are regenerated from the stored seeds."""
    start, n0 = SPLITS[split]
    seeds = list(range(start, start + (n or n0)))
    refs, labs = [], []
    t0 = time.time()
    for i in range(0, len(seeds), batch):
        lat, lab = ec.sample(gi.edm_sampler, ctx['net'], ctx['gnet'], seeds[i:i + batch], ctx['w'], num_steps=steps)
        refs.append(lat.float().cpu())
        labs.append(lab.argmax(1).cpu())
        print(f'refs {split}: {i + len(lat)}/{len(seeds)} {time.time() - t0:.0f}s', flush=True)
    out = dict(seeds=seeds, labels=torch.cat(labs), ref=torch.cat(refs), teacher=TEACHER if steps == TEACHER_STEPS else f'EDM2 Heun {steps} steps', split=split)
    if split == 'bank':
        out['feats'] = ctx['feat'](out['ref'].cuda()).cpu()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    torch.save(out, f'{out_dir}/{split}.pt')
    print(json.dumps({'split': split, 'n': len(seeds), 'steps': steps, 'gen_s_per_1k': (time.time() - t0) / len(seeds) * 1000}), flush=True)


@torch.no_grad()
def make_teacher_traj(ctx, out, n=512, steps=TEACHER_STEPS, batch=64):
    """Heun-64 teacher (same arithmetic as generate_images.edm_sampler, S_churn 0) on the first n bank seeds: fp16 states x_i and guided outputs D(x_i, t_i) at its own 64 sigmas t_0..t_63."""
    start, _ = SPLITS['bank']
    seeds = list(range(start, start + n))
    t = rho_sigmas(steps - 1)
    t = torch.cat([torch.tensor(t, dtype=torch.float32), torch.zeros(1)]).cuda()
    xs, dens, fin = [], [], []
    t0 = time.time()
    for b in range(0, n, batch):
        noise, labels = seed_inputs(ctx['net'], seeds[b:b + batch])
        x = noise * t[0]
        sx, sd = [], []
        for i in range(steps):
            dx = guided(ctx['net'], ctx['gnet'], ctx['w'], x, t[i], labels)
            sx.append(x.half().cpu())
            sd.append(dx.half().cpu())
            d_cur = (x - dx) / t[i]
            x_next = x + (t[i + 1] - t[i]) * d_cur
            if i < steps - 1:
                x_next = x + (t[i + 1] - t[i]) * (0.5 * d_cur + 0.5 * (x_next - guided(ctx['net'], ctx['gnet'], ctx['w'], x_next, t[i + 1], labels)) / t[i + 1])
            x = x_next
        xs.append(torch.stack(sx, 1))
        dens.append(torch.stack(sd, 1))
        fin.append(x.cpu())
    ref = torch.load(REFS / 'bank.pt')['ref'][:n]
    err = float((torch.cat(fin) - ref).abs().max())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(seeds=seeds, sigmas=t[:-1].cpu(), states=torch.cat(xs), dens=torch.cat(dens), teacher=TEACHER, final_vs_bank_maxabs=err), out)
    info = dict(n=n, steps=steps, final_vs_bank_maxabs=err, gpu_min=(time.time() - t0) / 60)
    print(json.dumps(info), flush=True)
    return info


def ctl_hook(net, noise, labels, gnet, guidance, randn_like, control):
    sig, C, xi = control
    return rollout(net, gnet, guidance, noise, labels, sig, C, xi)


def load_control(name, device='cuda'):
    p = json.load(open(CONTROLS / f'{name}.json'))
    xi = torch.tensor(p['xi'], dtype=torch.float32, device=device) if p.get('xi') is not None else None
    return p, (torch.tensor(p['sigmas'], dtype=torch.float32, device=device), torch.tensor(p['C'], dtype=torch.float32, device=device), xi)


def run_shard(control, shard, nshards, num_images, out, batch=64, seed_start=0, suffix=''):
    per = num_images // nshards
    seeds = list(range(seed_start + shard * per, seed_start + (shard + 1) * per))
    t0 = time.time()
    net, gnet, encoder, guidance = ec.load_nets(PRESET)
    p, ctl = load_control(control)
    guidance = torch.tensor(p['cfg_w'], dtype=torch.float32, device='cuda') if p.get('cfg_w') is not None else guidance
    stats = ec.StreamStats()
    t_load = time.time() - t0
    for i in range(0, len(seeds), batch):
        lat, _ = ec.sample(ctl_hook, net, gnet, seeds[i:i + batch], guidance, control=ctl)
        stats.update(ec.decode(encoder, lat))
        if (i // batch) % 20 == 0:
            print(f'{control} shard {shard}: {stats.n}/{len(seeds)} {time.time() - t0:.0f}s', flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    stats.save(out)
    print(json.dumps({'control': control, 'shard': shard, 'n': len(seeds), 'load_s': t_load, 's_per_1k': (time.time() - t0 - t_load) / len(seeds) * 1000}), flush=True)
    merge_if_complete(control, out, nshards, seed_start, suffix)


def merge_if_complete(control, out, nshards, seed_start=0, suffix=''):
    """The shard that finds all sibling shard files present merges the arm (mkdir lock: exactly one merger)."""
    prefix = str(out).rsplit('_shard', 1)[0]
    feats = [f'{prefix}_shard{i}.npz' for i in range(nshards)]
    if not all(os.path.exists(f) for f in feats):
        return
    try:
        os.mkdir(f'{prefix}_merge.lock')
    except FileExistsError:
        return
    run_merge(control, feats, f'{prefix}_merged.npz', seed_start, suffix)
    os.rmdir(f'{prefix}_merge.lock')


def run_merge(control, feats, out_stats, seed_start=0, suffix=''):
    p = json.load(open(CONTROLS / f'{control}.json'))
    stats = ec.merge_shards(feats)
    res = ec.metrics(stats)
    row = dict(method=p['method'] + suffix, nfe=p['n'], fid=float(res['fid']), fd_dinov2=float(res['fd_dinov2']), n=stats['num_images'], seeds='%d-%d' % (seed_start, seed_start + stats['num_images'] - 1),
               schedule='learned log-sigma steps (init EDM rho-7) + ' + p.get('family', 'ours3') + ' history weights' + (' + evaluation-time xi' if p.get('xi') is not None else ''),
               source='ours', guidance=GUIDANCE_NOTE, gpu_min=p['gpu_min'], objective=p['objective'], init=p['init'], budget_s=p['budget_s'], iters=p['iters'],
               best_it=p.get('best_it'), test_mse=p.get('test_mse'), test_mmd_bank=p.get('test_mmd'), variant=p.get('variant'), teacher=TEACHER, teacher_nfe=TEACHER_NFE, control=f'controls/{control}.json',
               code='scripts/oc_edm2.py + design_edm2.py; FID/FD-DINOv2 via edm2_common.StreamStats (NVlabs/edm2 detectors, img512.pkl ref)')
    if p.get('running'):
        row.update(running=p['running'], lam_run=p['lam_run'], running_feature=p['running_feature'])
    if NOGUID:
        row['preset'] = PRESET
    if suffix and not NOGUID:
        row['pop'] = 2
    shards = [np.load(f) for f in feats]
    np.savez(out_stats, **{k: sum(s[k] for s in shards) for k in shards[0].files})
    with open(X / 'results.jsonl', 'a') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)
    for f in feats:
        os.remove(f)


def main():
    pa = argparse.ArgumentParser()
    sub = pa.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('refs')
    r.add_argument('--splits', required=True)
    r.add_argument('--out-dir', default=str(REFS))
    r.add_argument('--starts', default='')
    s = sub.add_parser('shard')
    s.add_argument('--control', required=True)
    s.add_argument('--shard', type=int, required=True)
    s.add_argument('--nshards', type=int, required=True)
    s.add_argument('--num-images', type=int, default=50000)
    s.add_argument('--out', required=True)
    s.add_argument('--seed-start', type=int, default=0)
    s.add_argument('--suffix', default='')
    m = sub.add_parser('merge')
    m.add_argument('--control', required=True)
    m.add_argument('--feats', nargs='+', required=True)
    m.add_argument('--out-stats', required=True)
    a = pa.parse_args()
    if a.cmd == 'refs':
        splits = a.splits.split(',')
        for kv in filter(None, a.starts.split(',')):
            k, v = kv.split('=')
            SPLITS[k] = (int(v), SPLITS[k][1])
        ctx = load_ctx(dino='bank' in splits)
        for sp in splits:
            make_refs(ctx, sp, a.out_dir)
    elif a.cmd == 'shard':
        run_shard(a.control, a.shard, a.nshards, a.num_images, a.out, seed_start=a.seed_start, suffix=a.suffix)
    else:
        run_merge(a.control, a.feats, a.out_stats)


if __name__ == '__main__':
    main()
