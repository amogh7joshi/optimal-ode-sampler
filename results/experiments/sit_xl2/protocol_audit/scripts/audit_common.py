"""Inception pool/logit features (torch-fidelity inception-v3-compat) and FID / IS against the ADM npz statistics."""
import sys

sys.path.insert(0, 'sit_xl2/scripts')
sys.path.insert(0, 'sit_xl2/sota/scripts')

import numpy as np
import torch
from scipy import linalg
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

from sit_common import ADM, DEV, ROOT

OUT = f'{ROOT}/protocol_audit'


@torch.no_grad()
def inception_feats(imgs, batch=250):
    net = FeatureExtractorInceptionV3('inception-v3-compat', ['2048', 'logits_unbiased']).to(DEV).eval()
    pool, logits = [], []
    for i in range(0, len(imgs), batch):
        p, l = net(imgs[i:i + batch].to(DEV))
        pool.append(p.double().cpu())
        logits.append(l.double().cpu())
    return torch.cat(pool).numpy(), torch.cat(logits).numpy()


def frechet(mu1, s1, mu2, s2):
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean.real))


def fid_feats(f, ref_mu, ref_sigma):
    return frechet(f.mean(0), np.cov(f, rowvar=False), ref_mu, ref_sigma)


def inception_score(logits, splits=10):
    p = torch.softmax(torch.from_numpy(logits), 1).numpy()
    scores = []
    for part in np.array_split(p, splits):
        py = part.mean(0, keepdims=True)
        scores.append(np.exp((part * (np.log(part + 1e-12) - np.log(py + 1e-12))).sum(1).mean()))
    return float(np.mean(scores))


def adm_stats():
    z = np.load(ADM)
    return z['mu'], z['sigma']
