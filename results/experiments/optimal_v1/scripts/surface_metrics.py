"""Measurement 1: surface Chamfer distance (cm) and F-score at 5 cm between each N-step room and its 240-step reference, for every sampler."""
import json
import os
import sys
import time

sys.path.append('.')
sys.path.append('results/debug_visualizations/oc_steer/scripts')
sys.path.append('results/debug_visualizations/oc_sampler/schedule_v1/scripts')
sys.path.append('results/debug_visualizations/oc_sampler/optimal_v1/scripts')

import numpy as np
import torch

from eval_baselines import METHODS, NS, method_controls
from oc_steer import DEV, RUN_DIR
from optimal_sampler import rollout_eval
from schedule_test import make_noise, rms
from src.inference.scene_pipeline import ScenePipeline, _build_dataset_conditioning

SEEDS = tuple(range(10, 18))
OUT = 'results/debug_visualizations/oc_sampler/optimal_v1/baselines'
VOXEL_CM = 5.0
ISO = -0.5
TAU_CM = 5.0


def load_ref(seed):
    for d in ('results/debug_visualizations/oc_sampler/schedule_v1/fields', os.path.join(OUT, 'fields')):
        p = os.path.join(d, f'ref240_seed{seed}.pt')
        if os.path.exists(p):
            return torch.load(p).float().to(DEV)
    raise FileNotFoundError(seed)


def surface_points(x):
    return torch.nonzero(x < ISO).float() * VOXEL_CM


def nearest(a, b, chunk=4096):
    out = []
    for i in range(0, len(a), chunk):
        out.append(torch.cdist(a[i:i + chunk], b).min(dim=1).values)
    return torch.cat(out)


def surface_scores(x, ref):
    p, q = surface_points(x), surface_points(ref)
    d_pq, d_qp = nearest(p, q), nearest(q, p)
    chamfer = 0.5 * (d_pq.mean() + d_qp.mean()).item()
    prec = (d_pq <= TAU_CM).float().mean().item()
    rec = (d_qp <= TAU_CM).float().mean().item()
    f = 2 * prec * rec / max(prec + rec, 1e-12)
    return dict(chamfer_cm=chamfer, fscore_5cm=f, precision=prec, recall=rec, n_points=len(p), n_ref_points=len(q))


def main():
    t_start = time.time()
    os.makedirs(os.path.join(OUT, 'fields'), exist_ok=True)
    pipeline = ScenePipeline(torch.device(DEV))
    pipeline.add_level('coarse', RUN_DIR, dataset_type='scannet', autoguidance=True)
    handle = pipeline.levels['coarse']
    model = handle.generator
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dataset_cond = _build_dataset_conditioning(handle, 1, torch.device(DEV))
    cond = {'dataset': dataset_cond} if dataset_cond is not None else None
    res = {m: {str(n): {} for n in NS} for m in METHODS}
    with handle.pipeline.ema_context():
        for seed in SEEDS:
            ref = load_ref(seed)
            noise = make_noise(seed)
            for n in NS:
                for m in METHODS:
                    h, c = method_controls(m, n)
                    x = rollout_eval(model, cond, noise, h, c)[0, 0]
                    torch.save(x.half().cpu(), os.path.join(OUT, 'fields', f'{m}_N{n}_seed{seed}.pt'))
                    sc = surface_scores(x, ref)
                    sc['rms'] = rms(x, ref)
                    res[m][str(n)][str(seed)] = sc
                print(f'seed {seed} N={n} ' + ' '.join(f"{m}: cd={res[m][str(n)][str(seed)]['chamfer_cm']:.2f} f={res[m][str(n)][str(seed)]['fscore_5cm']:.3f}" for m in METHODS) + f' {time.time() - t_start:.0f}s', flush=True)
            with open(os.path.join(OUT, 'surface_metrics.json'), 'w') as f:
                json.dump(res, f)
    for n in NS:
        for m in METHODS:
            v = res[m][str(n)]
            print(f'N={n} {m}: chamfer {np.mean([v[s]["chamfer_cm"] for s in v]):.2f} cm, F@5cm {np.mean([v[s]["fscore_5cm"] for s in v]):.3f}, rms {np.mean([v[s]["rms"] for s in v]):.4f}', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
