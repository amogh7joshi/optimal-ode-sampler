"""sanity grid (8 classes, euler 25 steps) + throughput of the guided velocity"""
import sys, time
sys.path.insert(0, 'flowdcn/scripts')
import torch
from PIL import Image
import flowdcn_common as fc
from sit_common import decode, load_vae
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
net = fc.load_model()
g = torch.Generator().manual_seed(1)
x = torch.randn(8, 4, 32, 32, generator=g).cuda()
y = torch.tensor([88, 207, 279, 360, 387, 417, 933, 980]).cuda()
with torch.no_grad():
    for i in range(25):
        x = x + 0.04 * fc.guided_velocity(net, x, i / 25, y)
    img = decode(load_vae(), x.cpu())
    Image.fromarray(torch.cat(list(img), 2).permute(1, 2, 0).numpy()).save('flowdcn/smoke_grid.png')
    xb = torch.randn(125, 4, 32, 32).cuda(); yb = torch.randint(0, 1000, (125,)).cuda()
    for _ in range(2): fc.guided_velocity(net, xb, 0.5, yb)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(10): fc.guided_velocity(net, xb, 0.5, yb)
    torch.cuda.synchronize(); print('sec per NFE per 125 imgs', (time.time() - t) / 10, torch.cuda.get_device_name())
