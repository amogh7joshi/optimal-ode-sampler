"""Six feature nets on decoded images in [0, 1] (NCHW), each returning L2-normalised features; weights from local caches."""
import pickle
import sys

import torch
import torch.nn.functional as F

R = '.'
sys.path.insert(0, f'{R}/consolidated/regularity_fnet/scripts')

import fnet  # noqa: E402

INCEPTION = f'{R}/edm_cifar/ckpt/inception-2015-12-05.pkl'
NAMES = ['dino224', 'dino112', 'dino_native', 'vgg16', 'ssl_r18', 'inception']


def on01(phi):
    return lambda img: phi(img * 2 - 1)


def make_inception(dev):
    with open(INCEPTION, 'rb') as f:
        det = pickle.load(f).eval().to(dev)
    for p in det.parameters():
        p.requires_grad_(False)
    return lambda img: F.normalize(det(img * 255, return_features=True).float(), dim=-1)


def native_size(h):
    return h // 14 * 14


def build_all(res, dev):
    """res = side of the decoded image the nets see at native resolution."""
    return dict(
        dino224=on01(fnet.make_dino('dinov2_vitb14', 224, dev)),
        dino112=on01(fnet.make_dino('dinov2_vitb14', 112, dev)),
        dino_native=on01(fnet.make_dino('dinov2_vitb14', native_size(res), dev)),
        vgg16=on01(fnet.make_vgg(dev)),
        ssl_r18=on01(fnet.make_ssl(dev)),
        inception=make_inception(dev),
    )


if __name__ == '__main__':
    for res in (32, 64):
        phis = build_all(res, 'cpu')
        img = torch.rand(2, 3, res, res)
        for n, p in phis.items():
            o = p(img)
            print(res, n, tuple(o.shape), float(o.norm(dim=1).mean()))
        x = img.clone().requires_grad_(True)
        phis['inception'](x).sum().backward()
        print('incep grad ok', float(x.grad.abs().sum()))
