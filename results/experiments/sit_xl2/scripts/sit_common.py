"""Shared pieces: SiT-XL/2 ImageNet-256 + SD VAE, CFG velocity (t=0 noise, t=1 data), fp32 samplers, dopri5 reference, FID."""
import os
import sys

ROOT = 'sit_xl2'
sys.path.insert(0, os.path.join(ROOT, 'vendor'))
sys.path.insert(0, 'cifar10/vendor')
sys.modules['flash_attn'] = None  # diffusers rejects the installed flash-attn version; the VAE does not need it

import numpy as np
import torch
import torch_fidelity
from diffusers import AutoencoderKL
from torchdiffeq import odeint

from models import SiT_XL_2

DEV = 'cuda'
CFG = 1.5
GUIDANCE = os.environ.get('SIT_GUIDANCE', 'g15c3')
assert GUIDANCE in ('g15c3', 'g1375c4', 'nocfg'), GUIDANCE
NULL = 1000
CKPT = os.path.join(ROOT, 'ckpt', 'SiT-XL-2-256x256.pt')
ADM = os.path.join(ROOT, 'ckpt', 'VIRTUAL_imagenet256_labeled.npz')
FID_CACHE = os.path.join(ROOT, 'ckpt', 'fid_cache')
PANEL_CLASSES = (88, 207, 279, 360, 387, 417, 933, 980)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def load_model():
    net = SiT_XL_2(input_size=32, num_classes=1000, learn_sigma=True)
    state = torch.load(CKPT, map_location='cpu')
    net.load_state_dict(state['ema'] if 'ema' in state else state)
    net = net.to(DEV).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def load_vae():
    vae = AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-ema').to(DEV).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


def velocity(net, x, t, y):
    """Guided velocity; t scalar, t=0 noise, t=1 data; mirrors SiT ode drift + forward_with_cfg (first half of the CFG batch)."""
    b = x.shape[0]
    t = torch.as_tensor(t, dtype=torch.float32, device=x.device)
    if GUIDANCE == 'nocfg':
        return net.forward(x, t.expand(b), y)
    if GUIDANCE == 'g1375c4':
        cond, uncond = net.forward(torch.cat([x, x]), t.expand(2 * b), torch.cat([y, torch.full_like(y, NULL)])).chunk(2)
        return uncond + 1.375 * (cond - uncond)
    xx = torch.cat([x, x])
    yy = torch.cat([y, torch.full_like(y, NULL)])
    return net.forward_with_cfg(xx, t.expand(2 * b), yy, CFG)[:b]


def guided_path(path):
    """Guidance-specific variant of a g15c3 file path: name.ext -> name_<tag>.ext when SIT_GUIDANCE != g15c3."""
    if GUIDANCE == 'g15c3':
        return path
    stem, ext = os.path.splitext(path)
    return f'{stem}_{GUIDANCE}{ext}'


def make_pairs(seed, n, balanced=False):
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(n, 4, 32, 32, generator=g)
    y = torch.arange(n) % 1000 if balanced else torch.randint(0, 1000, (n,), generator=g)
    return noise, y


def multistep(net, x, y, h, c):
    """x_{k+1} = x_k + h_k [(1+c_k) v_k - c_k v_{k-1}], c_0 = 0; differentiable if h, c are tensors needing grad."""
    t = 0.0
    v_prev = torch.zeros_like(x)
    for k in range(len(h)):
        v = velocity(net, x, t, y)
        x = x + h[k] * ((1.0 + c[k]) * v - c[k] * v_prev)
        v_prev = v
        t = t + h[k]
    return x


def uniform_controls(n, c_const):
    h = np.full(n, 1.0 / n)
    c = np.full(n, c_const)
    c[0] = 0.0
    return h, c


def tensors(h, c):
    return torch.tensor(h, dtype=torch.float32, device=DEV), torch.tensor(c, dtype=torch.float32, device=DEV)


@torch.no_grad()
def sample(net, noise, y, h, c, batch):
    h, c = tensors(h, c)
    return torch.cat([multistep(net, noise[i:i + batch].to(DEV), y[i:i + batch].to(DEV), h, c).cpu() for i in range(0, len(noise), batch)])


@torch.no_grad()
def reference_batch(net, x, y, tol):
    """Adaptive dopri5 fine solution on the guided field; returns (latent, nfe)."""
    count = [0]
    t_span = torch.tensor([0.0, 1.0], device=x.device)
    out = odeint(lambda t, s: counted(net, s, t, y, count), x, t_span, rtol=tol, atol=tol, method='dopri5')[-1]
    return out, count[0]


def counted(net, s, t, y, count):
    count[0] += 1
    return velocity(net, s, t, y)


@torch.no_grad()
def reference(net, noise, y, tol, batch):
    outs, nfes = [], []
    for i in range(0, len(noise), batch):
        o, n = reference_batch(net, noise[i:i + batch].to(DEV), y[i:i + batch].to(DEV), tol)
        outs.append(o.cpu())
        nfes.append(n)
    return torch.cat(outs), nfes


@torch.no_grad()
def decode(vae, z, batch=50):
    out = []
    for i in range(0, len(z), batch):
        img = vae.decode(z[i:i + batch].to(DEV) / 0.18215).sample
        out.append(((img + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu())
    return torch.cat(out)


class ImageSet(torch.utils.data.Dataset):
    """uint8 CHW tensors; accepts NHWC numpy (ADM npz) or NCHW tensors."""

    def __init__(self, imgs):
        self.imgs = torch.from_numpy(imgs).permute(0, 3, 1, 2) if isinstance(imgs, np.ndarray) else imgs

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.imgs[i]


def adm_images():
    return np.load(ADM)['arr_0']


def fid_of(imgs):
    os.makedirs(FID_CACHE, exist_ok=True)
    m = torch_fidelity.calculate_metrics(input1=ImageSet(imgs), input2=ImageSet(adm_images()), input2_cache_name='adm_imagenet256_labeled',
                                         fid=True, cuda=True, cache_root=FID_CACHE, verbose=False, batch_size=250)
    return float(m['frechet_inception_distance'])
