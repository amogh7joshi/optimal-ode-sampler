"""E3 merge: results.json and README.md from edm2_N*.json / sit_N*.json (per-sample L2 mean/median next to the existing FID-50k / FD-DINOv2)."""
import json
from pathlib import Path

import numpy as np

E3 = Path('final_ours/analysis/E3')
f = lambda v: 'pending' if v is None else f'{v:.3f}'


def main():
    res, lines = {}, ['# E3 pointwise (latent L2 to reference) vs distributional error', 'EDM2-S guid-fid: 10k noises/classes, seeds 6000000-6009999, reference Heun 32 steps (63 NFE). SiT-XL/2 cfg 1.375 all-channel: make_pairs(31, 10000, balanced), reference Euler 250.',
                       'L2 = ||x_N - x_ref|| over the flattened latent per sample; FID-50k / FD-DINOv2-50k copied from the existing results files ("pending" = no result file entry). Baselines: EDM2 GAS (gas_A), iPNDM (ipndm_poly7), DPM-Solver++3M (dpmpp3m_poly7); SiT in-class DSS (ctl_dssgrid_sit), DPM++2M, UniPC3, AB3.', '']
    for model in ('edm2', 'sit'):
        for fp in sorted(E3.glob(f'{model}_N*.json')):
            d = json.load(open(fp))
            res[f'{model}_{fp.stem}'] = d
            lines += [f'## {model} {fp.stem.split("_")[1]}', '| method | kind | L2 mean | L2 median | FID-50k | FD-DINOv2-50k |', '|---|---|---|---|---|---|']
            lines += [f"| {k} | {v['kind']} | {v['l2_mean']:.3f} | {v['l2_median']:.3f} | {f(v['fid'])} | {f(v['fd_dinov2'])} |" for k, v in d.items()]
            ours = [v for k, v in d.items() if v['kind'] == 'ours']
            if ours:
                lines.append(f"| ours seed mean | ours | {np.mean([v['l2_mean'] for v in ours]):.3f} | {np.mean([v['l2_median'] for v in ours]):.3f} | {f(np.mean([v['fid'] for v in ours]))} | {f(np.mean([v['fd_dinov2'] for v in ours]))} |")
            lines.append('')
    json.dump(res, open(E3 / 'results.json', 'w'), indent=1)
    (E3 / 'README.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
