"""Quick check: load EMA model, 100-step Euler on 64 noises, save grid, time."""
import time

import torch
from torchvision.utils import save_image

from cifar_common import DEV, ROOT, load_model, make_noise, multistep, to_uint8, uniform_controls

net = load_model()
x = make_noise(0, 64).to(DEV)
h, c = uniform_controls(100, 0.0)
with torch.no_grad():
    torch.cuda.synchronize()
    t0 = time.time()
    y = multistep(net, x, h, c)
    torch.cuda.synchronize()
print(f'100-step Euler, 64 samples: {time.time() - t0:.2f}s ({(time.time() - t0) / 100 * 1000:.1f} ms/eval at batch 64)')
print('range', y.min().item(), y.max().item())
save_image(to_uint8(y).float() / 255, f'{ROOT}/quick_euler100.png', nrow=8)
