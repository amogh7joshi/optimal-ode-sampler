"""Merge design summary and FID results into summary.json, FID of the dopri5 reference shards, fid_vs_N.png."""
import glob
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from sit_common import ROOT, fid_of

NS = (5, 10, 20)
SAMPLERS = ('euler', 'ab2', 'optimal')
summary = json.load(open(f'{ROOT}/summary_design.json'))
shards = [np.load(p) for p in sorted(glob.glob(f'{ROOT}/fid/ref_shard*.npy'))]
if shards:
    ref = np.concatenate(shards)
    summary['fid_reference'] = fid_of(torch.from_numpy(ref))
    summary['fid_reference_n'] = len(ref)
for s in SAMPLERS:
    for n in NS:
        try:
            summary['results'][f'{s}_N{n}']['fid'] = json.load(open(f'{ROOT}/fid/{s}_N{n}.json'))['fid']
        except FileNotFoundError:
            pass
summary['fid_note'] = 'FID-10k of 256x256 decoded samples vs the 10k-image ADM ImageNet-256 reference batch (torch_fidelity Inception); not comparable to FID-50k'
with open(f'{ROOT}/summary.json', 'w') as f:
    json.dump(summary, f, indent=1)
fig, ax = plt.subplots(figsize=(5.5, 4))
for s in SAMPLERS:
    ax.plot(NS, [summary['results'][f'{s}_N{n}'].get('fid', np.nan) for n in NS], 'o-', label=s)
if 'fid_reference' in summary:
    ax.axhline(summary['fid_reference'], color='k', ls='--', label='fine reference (dopri5)')
ax.set_xscale('log')
ax.set_xticks(NS, [str(n) for n in NS])
ax.set_xlabel('steps N (2 network evals each, CFG 1.5)')
ax.set_ylabel('FID-10k vs ADM ref batch')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f'{ROOT}/panels/fid_vs_N.png', dpi=140)
