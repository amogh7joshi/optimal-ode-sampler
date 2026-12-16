import sys, json
from pathlib import Path
import numpy as np, torch
from PIL import Image
OC = Path('.')
sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
import structure as st  # noqa
import gas_edm2 as ge  # noqa
oc, ec = st.oc, st.ec
OUT = OC / 'final_ours/edm2/poster/png'
CLS = [88, 207, 980, 437]
ctx = oc.load_ctx(dino=False)
net, gnet, w, enc = ctx['net'], ctx['gnet'], ctx['w'], ctx['encoder']
noise, _ = oc.seed_inputs(net, [0, 1, 2, 3])
labels = torch.eye(net.label_dim, device='cuda')[torch.tensor(CLS, device='cuda')]
p = json.load(open(OC / 'final_ours/edm2/controls/finB_N4_s125_ema.json'))
a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device='cuda') for k in ('a', 'B', 'tau'))
N = 4

def save(lat, tag):
    img = ec.decode(enc, lat).permute(0, 2, 3, 1).cpu().numpy()
    for i, c in enumerate(CLS):
        Image.fromarray(img[i]).save(OUT / f'noise{i}_cls{c}_{tag}.png')

with torch.no_grad():
    F, U = [], []
    for k in range(N + 1):
        u = a[k] * noise
        for j in range(min(k, N)):
            u = u + B[k, j] * F[j]
        U.append(u)
        s = (tau[k] if k < N else a[k]).float()
        d = oc.guided(net, gnet, w, u, s, labels)
        if k < N:
            F.append(d)
        save(u, f'x{k}')
        save(d, f'D{k}')
    sig = torch.tensor(oc.rho_sigmas(N), dtype=torch.float32, device='cuda')
    traj = []
    xe = oc.rollout(net, gnet, w, noise, labels, sig, torch.zeros(N, N, device='cuda'), traj=traj)
    for k, (xk, _) in enumerate(traj):
        save(xk, f'euler_x{k}')
    save(xe, f'euler_x{N}')
    save(xe, 'euler_final')
    gs = ge.load_student(ctx, 'gas_A_N4')
    save(ge.student_hook(gs)(net, noise, labels, gnet, w, None), 'gas_final')
print('done', flush=True)
