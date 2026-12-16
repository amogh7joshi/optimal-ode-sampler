"""50k FID of a uint8 npy via edm_common.fid (EDM Inception + CIFAR-10 ref stats); appends a row to edm_cifar/results.jsonl."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import edm_common as ec  # noqa: E402

RES = Path(__file__).resolve().parents[2] / 'results.jsonl'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--npy', required=True)
    p.add_argument('--method', required=True)
    p.add_argument('--nfe', type=int, required=True)
    p.add_argument('--seeds', default='50000-99999')
    p.add_argument('--notes', default='')
    p.add_argument('--expect', type=float)
    p.add_argument('--tol', type=float, default=0.15)
    p.add_argument('--results', default=str(RES))
    a = p.parse_args()
    imgs = np.load(a.npy)
    f = ec.fid(imgs)
    print(f'FID {a.method} N{a.nfe} n={len(imgs)}: {f:.4f}', flush=True)
    ec.log_result(a.results, method=a.method, nfe=a.nfe, fid=f, n=len(imgs), seeds=a.seeds, schedule='learned', afs='false', source='ours (gas_cifar.py port)', code='gs_confound/scripts/gas_cifar.py', notes=a.notes)
    if a.expect is not None and abs(f - a.expect) > a.tol:
        raise SystemExit(f'CONTROL MISMATCH: {f:.4f} vs expected {a.expect} (tol {a.tol})')


if __name__ == '__main__':
    main()
