"""FD-DINOv2 (EDM2 protocol: DINOv2 ViT-L/14 CLS, bicubic antialias resize to 224, ImageNet norm) for the EDM pixel nets, plus CLI: ref | png | classical.
Refs: <model_dir>/refs_dino/<ds>.npz (mu, sigma) of the training set (CIFAR-10 train 50k; FFHQ-64 70k; AFHQv2-64 15803 LANCZOS from 512). CLI needs DS env (cifar10|ffhq|afhqv2)."""
import argparse
import io
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import torch

OC = Path(__file__).resolve().parents[2]
HUB = OC / 'edm2_img512' / 'cache' / 'torch_hub'
RAW = OC / 'edm_ffhq_afhq' / 'rawdata'
CIFAR_DIR = Path('/scratch/gpfs/FHEIDE/data_original/cifar10/cifar-10-batches-py')
REFDIR = dict(cifar10=OC / 'edm_cifar' / 'refs_dino', ffhq=OC / 'edm_ffhq_afhq' / 'refs_dino', afhqv2=OC / 'edm_ffhq_afhq' / 'refs_dino')
RESULTS = dict(cifar10=OC / 'edm_cifar' / 'results.jsonl', ffhq=OC / 'edm_ffhq_afhq' / 'results.jsonl', afhqv2=OC / 'edm_ffhq_afhq' / 'results.jsonl')
MEAN = torch.tensor([0.485, 0.456, 0.406]).reshape(1, -1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).reshape(1, -1, 1, 1)
_det = {}


def detector(device='cuda'):
    if 'm' not in _det:
        torch.hub.set_dir(str(HUB))
        m = torch.hub.load(str(HUB / 'facebookresearch_dinov2_main'), 'dinov2_vitl14', source='local', verbose=False)
        _det['m'] = m.eval().requires_grad_(False).to(device)
    return _det['m']


@torch.no_grad()
def stats(images, batch=250, device='cuda'):
    """images: uint8 NHWC numpy (or iterable of such chunks). Returns mu, sigma (float64 numpy)."""
    m = detector(device)
    s = torch.zeros(1024, dtype=torch.float64, device=device)
    o = torch.zeros(1024, 1024, dtype=torch.float64, device=device)
    n = 0
    for i in range(0, len(images), batch):
        x = torch.from_numpy(np.ascontiguousarray(images[i:i + batch])).permute(0, 3, 1, 2).to(device).float()
        x = torch.nn.functional.interpolate(x, size=(224, 224), mode='bicubic', antialias=True) / 255
        x = (x - MEAN.to(device)) / STD.to(device)
        f = m(x).to(torch.float64)
        s += f.sum(0)
        o += f.T @ f
        n += len(f)
    mu = s / n
    return mu.cpu().numpy(), ((o - n * torch.outer(mu, mu)) / (n - 1)).cpu().numpy()


def fd(mu, sigma, ref):
    r = np.load(ref)
    sq, _ = scipy.linalg.sqrtm(sigma @ r['sigma'], disp=False)
    return float(np.square(mu - r['mu']).sum() + np.trace(sigma + r['sigma'] - 2 * np.real(sq)))


def fd_dinov2(images, ds):
    return fd(*stats(images), REFDIR[ds] / f'{ds}.npz')


def score(images, ds, ec):
    """FID (EDM inception via ec.fid, dataset ref npz) and FD-DINOv2 from one uint8 NHWC array."""
    return ec.fid(images), fd_dinov2(images, ds)


def train_images(ds):
    if ds == 'cifar10':
        xs = [pickle.load(open(CIFAR_DIR / f'data_batch_{i}', 'rb'), encoding='bytes')[b'data'] for i in range(1, 6)]
        return np.concatenate(xs).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    import zipfile
    from PIL import Image
    if ds == 'ffhq':
        z = zipfile.ZipFile(RAW / 'ffhq' / 'ffhq-64x64.zip')
        names = sorted(n for n in z.namelist() if n.endswith('.png'))
        return np.stack([np.array(Image.open(io.BytesIO(z.read(n))).convert('RGB')) for n in names])
    import pyarrow.parquet as pq
    out = []
    for p in sorted((RAW / 'afhqv2').glob('*.parquet')):
        for b in pq.read_table(p, columns=['image']).column('image').to_pylist():
            out.append(np.array(Image.open(io.BytesIO(b['bytes'])).convert('RGB').resize((64, 64), Image.Resampling.LANCZOS)))
    return np.stack(out)


def make_ref(ds):
    imgs = train_images(ds)
    print(f'{ds} train images {imgs.shape}', flush=True)
    mu, sigma = stats(imgs)
    REFDIR[ds].mkdir(parents=True, exist_ok=True)
    np.savez(REFDIR[ds] / f'{ds}.npz', mu=mu, sigma=sigma, n=len(imgs))


def log_row(ds, method, nfe, fid, dino, n, seeds, **kw):
    row = dict(dataset=ds, method=method, nfe=nfe, fid=fid, fd_dinov2=dino, n=n, seeds=seeds, **kw)
    with open(RESULTS[ds], 'a') as f:
        f.write(json.dumps(row) + '\n')
    print(f'{ds} {method} N{nfe} fid={fid:.3f} fd_dinov2={dino:.3f}', flush=True)


def main():
    ds = os.environ['DS']
    sys.path.insert(0, str(OC / 'edm_cifar' / 'scripts'))
    sys.path.insert(0, str(OC / 'edm_ffhq_afhq' / 'scripts'))
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['ref', 'png', 'classical'])
    pa.add_argument('--dir')
    pa.add_argument('--method')
    pa.add_argument('--nfe', type=int)
    pa.add_argument('--seeds', default='50000-99999')
    pa.add_argument('--arms', default='')
    a = pa.parse_args()
    if a.cmd == 'ref':
        make_ref(ds)
        return
    if ds != 'cifar10':
        import ffq  # noqa: F401
    import edm_common as ec
    code = 'edm_cifar/scripts/dino_metric.py'
    if a.cmd == 'png':
        from PIL import Image
        imgs = np.stack([np.array(Image.open(p).convert('RGB')) for p in sorted(Path(a.dir).glob('*.png'))])
        assert len(imgs) == 50000, len(imgs)
        fid, dino = score(imgs, ds, ec)
        log_row(ds, f'{a.method}_dino', a.nfe, fid, dino, len(imgs), a.seeds, source='official', code=f'3145tttt/GAS generate.py; {code}')
        return
    net = ec.load_net()
    for arm in a.arms.split(','):
        parts = arm.split(':')
        name, nfe, afs = parts[0], int(parts[1]), len(parts) > 2 and parts[2] == 'afs'
        t0 = time.time()
        with torch.no_grad():
            imgs = ec.gen(ec.diff_sampler(name, nfe, afs), net, list(range(50000)), 1000 if ds == 'cifar10' else 250)
        fid, dino = score(imgs, ds, ec)
        log_row(ds, name + ('_afs' if afs else '') + '_dino', nfe, fid, dino, 50000, '0-49999', source='official', code=f'zju-pi/diff-sampler diff-solvers-main; {code}')
        print(f'{arm} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
