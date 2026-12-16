"""MSE vs dopri5 reference on 64 test samples at CFG 1.5 (3 channels) for dpmpp2m (uniform t) and dpmpp2m_lsnr."""
import sys
sys.path.insert(0, 'sit_xl2/bench/scripts')
import torch
import gen_arm_new as g
from sit_common import DEV, ROOT, load_model

r = torch.load(f'{ROOT}/refs.pt')['test']
x, y, ref = r['noise'][:64].to(DEV), r['y'][:64].to(DEV), r['ref'][:64].to(DEV)
net = load_model()
for n in (2, 3, 4, 5, 6, 8, 10, 15, 20):
    out = {k: ((g.run_solver(net, x, y, k, n, 1.5, False) - ref) ** 2).mean().item() for k in ('dpmpp2m', 'dpmpp2m_lsnr')}
    print(n, out, flush=True)
