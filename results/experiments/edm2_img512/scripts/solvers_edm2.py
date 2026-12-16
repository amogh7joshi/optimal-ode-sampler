"""EDM2-S solver benchmark hooks: official diff-sampler solvers on the guided denoiser, EDM2 Heun, GITS, sharded streamed evals."""
import argparse
import ast
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edm2_common as ec  # noqa: E402

X = ec.X
DS = X.parent / 'edm_cifar' / 'vendor' / 'diff-sampler'
sys.path.insert(0, str(DS / 'diff-solvers-main'))
import solver_utils  # noqa: E402
import solvers  # noqa: E402

# the official DPM-Solver++/UniPC clamp x0 to [-1,1] pixel range; EDM2 latents are not, so disable it
solvers.dynamic_thresholding_fn = lambda x0: x0
solver_utils.dynamic_thresholding_fn = lambda x0: x0

PRESET = os.environ.get('EDM2_PRESET', 'edm2-img512-s-guid-fid')
NOGUID = PRESET == 'edm2-img512-s-fid'
SIGMA_MIN, SIGMA_MAX = 0.002, 80.0
# arm -> (fn, schedule, extra kwargs, nfe_per_step); heun_edm is gi.edm_sampler (odd NFE, last step Euler to 0)
ARMS = {
    'euler_poly7': ('euler_sampler', 'polynomial', {}, 1),
    'heun_edm_poly7': ('heun_edm', 'polynomial', {}, None),
    'heun_ds_poly7': ('heun_sampler', 'polynomial', {}, 2),
    'ipndm_poly7': ('ipndm_sampler', 'polynomial', dict(max_order=4), 1),
    'dpmpp2m_logsnr': ('dpm_pp_sampler', 'logsnr', dict(max_order=2, predict_x0=True, lower_order_final=True), 1),
    'dpmpp2m_poly7': ('dpm_pp_sampler', 'polynomial', dict(max_order=2, predict_x0=True, lower_order_final=True), 1),
    'dpmpp3m_logsnr': ('dpm_pp_sampler', 'logsnr', dict(max_order=3, predict_x0=True, lower_order_final=True), 1),
    'dpmpp3m_poly7': ('dpm_pp_sampler', 'polynomial', dict(max_order=3, predict_x0=True, lower_order_final=True), 1),
    'unipc3_logsnr': ('unipc_sampler', 'logsnr', dict(max_order=3, predict_x0=True, lower_order_final=True, variant='bh2'), 1),
    'unipc3_poly7': ('unipc_sampler', 'polynomial', dict(max_order=3, predict_x0=True, lower_order_final=True, variant='bh2'), 1),
    'gits_ipndm': ('ipndm_sampler', 'gits', dict(max_order=4), 1),
}
VALID_NFE = {'heun_ds_poly7': {4, 6, 8, 10}}
GITS_TEA = 61
GITS_DIR = X / 'noguid' / 'gits' if NOGUID else X / 'gits'
GITS_JSON = GITS_DIR / 'dp.json'


class GuidedDenoiser:
    """Callable (x, sigma, class_labels) -> guided denoised, the interface of the diff-sampler solvers."""

    def __init__(self, net, gnet, guidance):
        self.net, self.gnet, self.guidance = net, gnet, guidance
        self.sigma_min, self.sigma_max = SIGMA_MIN, SIGMA_MAX

    def __call__(self, x, t, class_labels=None):
        dx = self.net(x, t, class_labels).to(torch.float32)
        if self.guidance == 1:
            return dx
        return self.gnet(x, t, class_labels).to(torch.float32).lerp(dx, self.guidance)


def load_fn(path, names):
    """Pulls plain functions out of an official file by ast, avoiding its module-name clashes."""
    src = Path(path).read_text()
    keep = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {'np': np, 'torch': torch}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), 'exec'), ns)
    return [ns[n] for n in names]


def student_grid(arm, nfe, device, sigma_min=SIGMA_MIN):
    fn, sched, kw, per = ARMS[arm]
    num_steps = nfe // per + 1
    if sched == 'gits':
        dp_list = json.load(open(GITS_JSON))[str(nfe)]
        tea = solver_utils.get_schedule(GITS_TEA, SIGMA_MIN, SIGMA_MAX, device=device, schedule_type='polynomial', schedule_rho=7)
        return tea[dp_list]
    return solver_utils.get_schedule(num_steps, sigma_min, SIGMA_MAX, device=device, schedule_type=sched, schedule_rho=7)


def make_hook(arm, nfe, sigma_min=SIGMA_MIN):
    """Returns sampler_fn(net, noise, labels, gnet, guidance, randn_like) for edm2_common.sample."""
    fn, sched, kw, per = ARMS[arm]
    if nfe not in VALID_NFE.get(arm, {nfe}) or (fn == 'heun_edm' and nfe % 2 == 0):
        raise ValueError(f'{arm} is not defined at NFE {nfe}')
    if fn == 'heun_edm':
        return lambda net, noise, labels, gnet, guidance, randn_like: ec.gi.edm_sampler(
            net, noise, labels, gnet, num_steps=(nfe + 1) // 2, guidance=guidance, randn_like=randn_like)
    if per == 2 and nfe % 2:
        raise ValueError('even NFE only')

    def hook(net, noise, labels, gnet, guidance, randn_like):
        t_steps = student_grid(arm, nfe, noise.device, sigma_min)
        den = GuidedDenoiser(net, gnet, guidance)
        return getattr(solvers, fn)(den, noise.to(torch.float32), class_labels=labels, num_steps=len(t_steps), sigma_min=sigma_min,
                                    sigma_max=SIGMA_MAX, afs=False, t_steps=t_steps, **kw)
    return hook


def gits_search(num_warmup=64, batch=16, coeff=1.15, device='cuda'):
    """Official GITS: cost matrix ('dev' metric) from iPNDM teacher trajectories on the guided denoiser, then the official dp."""
    cal_deviation, dp = load_fn(DS / 'gits-main' / 'gits_utils.py', ['cal_deviation', 'dp'])
    net, gnet, enc, guidance = ec.load_nets(PRESET, device)
    den = GuidedDenoiser(net, gnet, guidance)
    t_steps = solver_utils.get_schedule(GITS_TEA, SIGMA_MIN, SIGMA_MAX, device=device, schedule_type='polynomial', schedule_rho=7)
    cost = torch.zeros((GITS_TEA, GITS_TEA), device=device)
    rounds = num_warmup // batch
    for r in range(rounds):
        seeds = list(range(100000 + r * batch, 100000 + (r + 1) * batch))
        rnd = ec.gi.StackedRandomGenerator(device, seeds)
        noise = rnd.randn([batch, net.img_channels, net.img_resolution, net.img_resolution], device=device)
        labels = torch.eye(net.label_dim, device=device)[rnd.randint(net.label_dim, size=[batch], device=device)]
        with torch.no_grad():
            traj, eps = solvers.ipndm_sampler(den, noise, class_labels=labels, num_steps=GITS_TEA, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX,
                                              t_steps=t_steps, max_order=4, return_inters=True, return_eps=True)
            dev_tea = cal_deviation(traj, net.img_channels, net.img_resolution, bs=batch).mean(dim=0)
            dev_tea = torch.cat([dev_tea, torch.zeros_like(dev_tea[:1])])
            for i in range(GITS_TEA - 1):
                for j in range(i + 1, GITS_TEA):
                    x_next = traj[i] + (t_steps[j] - t_steps[i]) * eps[i]
                    temp = torch.cat((traj[0].unsqueeze(0), x_next.unsqueeze(0), traj[-1].unsqueeze(0)), dim=0)
                    dev_stu = cal_deviation(temp, net.img_channels, net.img_resolution, bs=batch).mean(dim=0)
                    cost[i][j] += (dev_stu - dev_tea[j - 1]).mean()
        print(f'gits round {r + 1}/{rounds}', flush=True)
    cost = (cost / rounds).cpu().numpy()
    out = {str(n): [int(i) for i in dp(cost, n + 1, GITS_TEA, coeff)] for n in (3, 4, 5, 6, 8, 10)}
    GITS_DIR.mkdir(parents=True, exist_ok=True)
    GITS_JSON.write_text(json.dumps(out))
    np.save(GITS_DIR / 'cost.npy', cost)
    print(json.dumps(out), flush=True)


def run_shard(arm, nfe, shard, nshards, num_images, out, batch=32, device='cuda', seed_start=0, sigma_min=SIGMA_MIN):
    per = num_images // nshards
    seeds = list(range(seed_start + shard * per, seed_start + (shard + 1) * per))
    t0 = time.time()
    net, gnet, enc, guidance = ec.load_nets(PRESET, device)
    stats = ec.StreamStats(device)
    hook = make_hook(arm, nfe, sigma_min)
    t_s = t_d = t_f = 0.0
    for i in range(0, len(seeds), batch):
        a = time.time()
        lat, _ = ec.sample(hook, net, gnet, seeds[i:i + batch], guidance, device)
        torch.cuda.synchronize()
        b = time.time()
        imgs = ec.decode(enc, lat)
        torch.cuda.synchronize()
        c = time.time()
        stats.update(imgs)
        torch.cuda.synchronize()
        t_s += b - a
        t_d += c - b
        t_f += time.time() - c
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    stats.save(out)
    print(json.dumps({'arm': arm, 'nfe': nfe, 'shard': shard, 'n': len(seeds), 'sample_s_per_1k': t_s / len(seeds) * 1000,
                      'decode_s_per_1k': t_d / len(seeds) * 1000, 'feat_s_per_1k': t_f / len(seeds) * 1000, 'total_s': time.time() - t0}), flush=True)


def check(device='cuda'):
    """Heun hook vs direct EDM2 sampler (latents + 512-image stats) and adapter sanity of dpmpp3m at 63 NFE."""
    net, gnet, enc, guidance = ec.load_nets(PRESET, device)
    seeds = list(range(64))
    direct, _ = ec.sample(ec.gi.edm_sampler, net, gnet, seeds, guidance, device, num_steps=32)
    hook, _ = ec.sample(make_hook('heun_edm_poly7', 63), net, gnet, seeds, guidance, device)
    print('heun hook63 vs direct: max|diff|', (direct - hook).abs().max().item(), flush=True)
    dpm, _ = ec.sample(make_hook('dpmpp3m_poly7', 62), net, gnet, seeds, guidance, device)
    print('dpmpp3m62 vs heun63 rel L2', ((dpm - direct).norm() / direct.norm()).item(), flush=True)
    for arm, nfe in [('euler_poly7', 10), ('dpmpp3m_logsnr', 10), ('ipndm_poly7', 3)]:
        h = make_hook(arm, nfe)
        ec.sample(h, net, gnet, seeds[:32], guidance, device)
        torch.cuda.synchronize()
        t0 = time.time()
        lat, _ = ec.sample(h, net, gnet, seeds[:32], guidance, device)
        torch.cuda.synchronize()
        t1 = time.time()
        ec.decode(enc, lat)
        torch.cuda.synchronize()
        print(f'timing {arm} nfe {nfe}: sample {(t1 - t0) / 32 * 1000:.2f} s/1k decode {(time.time() - t1) / 32 * 1000:.2f} s/1k', flush=True)
    for name, fn in [('direct', lambda s: ec.sample(ec.gi.edm_sampler, net, gnet, s, guidance, device, num_steps=32)),
                     ('hook', lambda s: ec.sample(make_hook('heun_edm_poly7', 63), net, gnet, s, guidance, device))]:
        st = ec.StreamStats(device)
        for i in range(0, 512, 32):
            st.update(ec.decode(enc, fn(list(range(i, i + 32)))[0]))
        st.save(X / 'smoke' / f'check_{name}.npz')
    for name in ['direct', 'hook']:
        print(name, 'n=512', ec.metrics(ec.merge_shards([X / 'smoke' / f'check_{name}.npz'])), flush=True)


def merge(arm, nfe, feats, seed_start=0, suffix='', sigma_min=SIGMA_MIN):
    stats = ec.merge_shards(feats)
    res = ec.metrics(stats)
    fn, sched, kw, per = ARMS[arm]
    row = {'method': arm + suffix + ('' if sigma_min == SIGMA_MIN else f'_smin{round(sigma_min * 1000):03d}'), 'nfe': nfe, 'fid': res['fid'], 'fd_dinov2': res['fd_dinov2'], 'n': stats['num_images'],
           'seeds': '%d-%d' % (seed_start, seed_start + stats['num_images'] - 1), 'schedule': sched if sched != 'polynomial' else 'edm rho7',
           'source': 'official' if arm != 'gits_ipndm' else 'official (diff-sampler GITS dp, our guided-teacher search)',
           'code': 'diff-sampler solvers' if fn != 'heun_edm' else 'NVlabs/edm2 edm_sampler', 'preset': PRESET,
           'notes': 'NFE = guided denoiser calls (2 forwards each), no AFS'}
    if sigma_min != SIGMA_MIN:
        row['sigma_min'] = sigma_min
    if suffix and not NOGUID:
        row['pop'] = 2
    with open(X / 'results.jsonl', 'a') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['check', 'gits', 'shard', 'merge'])
    p.add_argument('--arm')
    p.add_argument('--nfe', type=int)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--nshards', type=int, default=1)
    p.add_argument('--num-images', type=int, default=50000)
    p.add_argument('--out')
    p.add_argument('--feats', nargs='+')
    p.add_argument('--seed-start', type=int, default=0)
    p.add_argument('--suffix', default='')
    p.add_argument('--sigma-min', type=float, default=SIGMA_MIN)
    a = p.parse_args()
    if a.cmd == 'check':
        check()
    elif a.cmd == 'gits':
        gits_search()
    elif a.cmd == 'shard':
        run_shard(a.arm, a.nfe, a.shard, a.nshards, a.num_images, a.out, seed_start=a.seed_start, sigma_min=a.sigma_min)
    else:
        merge(a.arm, a.nfe, a.feats, a.seed_start, a.suffix, a.sigma_min)


if __name__ == '__main__':
    main()
