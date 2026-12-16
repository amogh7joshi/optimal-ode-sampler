"""Quick check: 250-step Euler on 8 classes, decode, pixel stats, step timing at batch 64, dopri5 NFE, prime ADM FID cache."""
import time

import numpy as np
import torch
from torchvision.utils import save_image

from sit_common import PANEL_CLASSES, ROOT, DEV, adm_images, decode, fid_of, load_model, load_vae, make_pairs, multistep, reference, sample, uniform_controls, velocity

net = load_model()
vae = load_vae()
noise, _ = make_pairs(3, 8)
y = torch.tensor(PANEL_CLASSES)
h, c = uniform_controls(250, 0.0)
t0 = time.time()
z = sample(net, noise, y, h, c, 8)
print(f'250-step Euler, 8 samples: {time.time() - t0:.1f}s', flush=True)
img = decode(vae, z)
f = img.float()
print('latent mean/std', z.mean().item(), z.std().item(), 'pixel mean/std', f.mean().item(), f.std().item(), 'per-image std', f.flatten(1).std(1).tolist())
save_image(f / 255, f'{ROOT}/quick_euler250.png', nrow=8, padding=0)
x = torch.randn(64, 4, 32, 32, device=DEV)
yy = torch.randint(0, 1000, (64,), device=DEV)
with torch.no_grad():
    velocity(net, x, 0.5, yy)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(3):
        velocity(net, x, 0.5, yy)
    torch.cuda.synchronize()
print(f'CFG step at batch 64: {(time.time() - t0) / 3:.3f}s', flush=True)
noise8, y8 = make_pairs(0, 8)
for tol in (1e-5,):
    t0 = time.time()
    ref, nfe = reference(net, noise8, y8, tol, 8)
    print(f'dopri5 tol {tol}: nfe {nfe} {time.time() - t0:.1f}s', flush=True)
    for n in (5, 10, 20):
        hh, cc = uniform_controls(n, 0.0)
        print(n, 'euler mse', (sample(net, noise8, y8, hh, cc, 8) - ref).pow(2).mean().item(), flush=True)
a = adm_images()
print('adm', a.shape, a.dtype, flush=True)
print('fid of 1000 adm vs itself prime', fid_of(a[:1000]), flush=True)
