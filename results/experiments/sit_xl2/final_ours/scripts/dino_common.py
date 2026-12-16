"""FD-DINOv2 helpers: EDM2 DINOv2-L/14 detector (bicubic 224), per-shard feature sums, merge, Frechet distance vs a reference."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

X = Path('/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm2_img512')
os.environ.setdefault('DNNLIB_CACHE_DIR', str(X / 'cache'))
os.environ['HF_HUB_OFFLINE'] = '1'
sys.path.insert(0, str(X / 'vendor' / 'edm2'))

import dnnlib  # noqa: E402
import calculate_metrics as cm  # noqa: E402

METRIC = 'fd_dinov2'


def make_detector():
    return dnnlib.util.construct_class_by_name(**cm.metric_specs[METRIC].detector_kwargs)


class Accumulator:
    """Streams uint8 NCHW images through the detector, keeping sum and outer-product sum of the 1024-d features (as calculate_stats_for_iterable)."""

    def __init__(self, det=None, device='cuda'):
        self.det, self.device = det or make_detector(), device
        self.mu = torch.zeros(1024, dtype=torch.float64, device=device)
        self.sigma = torch.zeros(1024, 1024, dtype=torch.float64, device=device)
        self.n = 0

    @torch.no_grad()
    def update(self, imgs):
        for i in range(0, len(imgs), 64):
            f = self.det(imgs[i:i + 64].to(self.device)).to(torch.float64)
            self.mu += f.sum(0)
            self.sigma += f.T @ f
            self.n += len(f)

    def save(self, path):
        tmp = str(path) + '.tmp.npz'
        np.savez(tmp, n=np.array(self.n), mu=self.mu.cpu().numpy(), sigma=self.sigma.cpu().numpy())
        os.replace(tmp, path)


def merge(paths):
    shards = [np.load(p) for p in paths]
    n = int(sum(int(s['n']) for s in shards))
    mu = sum(s['mu'] for s in shards) / n
    return dict(n=n, mu=mu, sigma=(sum(s['sigma'] for s in shards) - np.outer(mu, mu) * n) / (n - 1))


def fd_dinov2(stats, ref_path):
    ref = np.load(ref_path)
    return cm.calculate_metrics_from_stats({METRIC: stats}, ref={METRIC: dict(mu=ref['mu'], sigma=ref['sigma'])}, metrics=[METRIC], verbose=False)[METRIC]
