"""EDM2 ImageNet-512 helpers: offline nets, sampler hook, streamed per-shard FID + FD-DINOv2 stats."""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

X = Path(__file__).resolve().parents[1]
os.environ.setdefault('DNNLIB_CACHE_DIR', str(X / 'cache'))
os.environ['HF_HUB_OFFLINE'] = '1'
sys.path.insert(0, str(X / 'vendor' / 'edm2'))

import diffusers.utils.import_utils as diffusers_iu  # noqa: E402

diffusers_iu._xformers_available = False  # xformers rejects the env's flash-attn version

import dnnlib  # noqa: E402
import calculate_metrics as cm  # noqa: E402
import generate_images as gi  # noqa: E402

MODEL_ROOT = 'https://nvlabs-fi-cdn.nvidia.com/edm2/posthoc-reconstructions'
REF_URL = 'https://nvlabs-fi-cdn.nvidia.com/edm2/dataset-refs/img512.pkl'
METRICS = ['fid', 'fd_dinov2']
README = {'edm2-img512-s-guid-fid': {'fid': 2.23}, 'edm2-img512-s-guid-dino': {'fd_dinov2': 52.32}, 'edm2-img512-s-fid': {'fid': 2.56}}


def load_nets(preset, device='cuda'):
    """Returns (net, gnet, encoder, guidance) for a generate_images preset (gnet None if unguided)."""
    cfg = gi.config_presets[preset]
    with dnnlib.util.open_url(cfg.net, verbose=False) as f:
        data = pickle.load(f)
    net = data['ema'].to(device)
    encoder = data['encoder']
    encoder.init(device)
    encoder.batch_size = 4
    gnet = None
    if cfg.get('gnet'):
        with dnnlib.util.open_url(cfg.gnet, verbose=False) as f:
            gnet = pickle.load(f)['ema'].to(device)
    return net, gnet, encoder, cfg.get('guidance', 1)


@torch.no_grad()
def sample(sampler_fn, net, gnet, seeds, guidance, device='cuda', **sampler_kwargs):
    """Seeds -> (final latents, labels). Per-seed noise and class label match generate_images.py."""
    rnd = gi.StackedRandomGenerator(device, seeds)
    noise = rnd.randn([len(seeds), net.img_channels, net.img_resolution, net.img_resolution], device=device)
    labels = torch.eye(net.label_dim, device=device)[rnd.randint(net.label_dim, size=[len(seeds)], device=device)]
    latents = sampler_fn(net=net, noise=noise, labels=labels, gnet=gnet if gnet is not None else net,
                         guidance=guidance, randn_like=rnd.randn_like, **sampler_kwargs)
    return latents, labels


@torch.no_grad()
def decode(encoder, latents):
    """Final latents -> uint8 NCHW images."""
    return encoder.decode(latents)


class StreamStats:
    """Accumulates sum and outer-product sums of detector features, exactly as calculate_stats_for_iterable does."""

    def __init__(self, device='cuda'):
        self.device = device
        self.detectors = {m: dnnlib.util.construct_class_by_name(**cm.metric_specs[m].detector_kwargs) for m in METRICS}
        self.mu = {m: torch.zeros([d.feature_dim], dtype=torch.float64, device=device) for m, d in self.detectors.items()}
        self.sigma = {m: torch.zeros([d.feature_dim] * 2, dtype=torch.float64, device=device) for m, d in self.detectors.items()}
        self.n = 0

    @torch.no_grad()
    def update(self, images):
        images = images.to(self.device)
        for m, d in self.detectors.items():
            f = d(images).to(torch.float64)
            self.mu[m] += f.sum(0)
            self.sigma[m] += f.T @ f
        self.n += images.shape[0]

    def save(self, path):
        arrs = {'n': np.array(self.n)}
        for m in METRICS:
            arrs[f'{m}_mu'] = self.mu[m].cpu().numpy()
            arrs[f'{m}_sigma'] = self.sigma[m].cpu().numpy()
        np.savez(path, **arrs)


def merge_shards(paths):
    """Merges per-shard sums into the stats dict used by calculate_metrics_from_stats."""
    shards = [np.load(p) for p in paths]
    n = int(sum(int(s['n']) for s in shards))
    stats = {'num_images': n}
    for m in METRICS:
        mu_sum = sum(s[f'{m}_mu'] for s in shards)
        sig_sum = sum(s[f'{m}_sigma'] for s in shards)
        mu = mu_sum / n
        stats[m] = dict(mu=mu, sigma=(sig_sum - np.outer(mu, mu) * n) / (n - 1))
    return stats


def metrics(stats):
    """FID and FD-DINOv2 of merged stats vs the cached ImageNet-512 reference."""
    return cm.calculate_metrics_from_stats(stats, ref=cm.load_stats(REF_URL, verbose=False), metrics=METRICS, verbose=False)


def run_shard(preset, shard, nshards, num_images, out, num_steps=32, batch=32, device='cuda'):
    """Generates and streams one shard of seeds [shard*per, (shard+1)*per), saves its feature sums to out."""
    per = num_images // nshards
    seeds = list(range(shard * per, (shard + 1) * per))
    t0 = time.time()
    net, gnet, encoder, guidance = load_nets(preset, device)
    stats = StreamStats(device)
    t_load = time.time() - t0
    t_gen = t_met = 0.0
    for i in range(0, len(seeds), batch):
        t1 = time.time()
        lat, _ = sample(gi.edm_sampler, net, gnet, seeds[i:i + batch], guidance, device, num_steps=num_steps)
        imgs = decode(encoder, lat)
        torch.cuda.synchronize()
        t2 = time.time()
        stats.update(imgs)
        torch.cuda.synchronize()
        t_gen += t2 - t1
        t_met += time.time() - t2
        print(f'{preset} shard {shard}: {stats.n}/{len(seeds)} gen {t_gen:.0f}s feat {t_met:.0f}s', flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    stats.save(out)
    n = len(seeds)
    print(json.dumps({'preset': preset, 'shard': shard, 'n': n, 'load_s': t_load, 'gen_s_per_1k': t_gen / n * 1000,
                      'feat_s_per_1k': t_met / n * 1000, 'total_s': time.time() - t0}), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('shard')
    s.add_argument('--preset', required=True)
    s.add_argument('--shard', type=int, required=True)
    s.add_argument('--nshards', type=int, default=10)
    s.add_argument('--num-images', type=int, default=50000)
    s.add_argument('--num-steps', type=int, default=32)
    s.add_argument('--out', required=True)
    m = sub.add_parser('merge')
    m.add_argument('--preset', required=True)
    m.add_argument('--feats', nargs='+', required=True)
    a = p.parse_args()
    if a.cmd == 'shard':
        run_shard(a.preset, a.shard, a.nshards, a.num_images, a.out, a.num_steps)
    else:
        stats = merge_shards(a.feats)
        res = metrics(stats)
        row = {'preset': a.preset, 'n': stats['num_images'], 'seeds': '0-%d' % (stats['num_images'] - 1), 'steps': 32, 'nfe': 63,
               'results': res, 'readme': README.get(a.preset), 'source': 'ours', 'code': 'NVlabs/edm2 edm_sampler'}
        with open(X / 'results.jsonl', 'a') as f:
            f.write(json.dumps(row) + '\n')
        print(json.dumps(row))


if __name__ == '__main__':
    main()
