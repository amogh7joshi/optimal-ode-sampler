"""Poster follow-up: Euler N=24 (EDM rho-7 grid, guid-fid guidance) on the poster noises/classes; decoded x_k and D(x_k; sigma_k) at k = 0, 8, 16, 24."""
import sys
from pathlib import Path
import torch
from PIL import Image
OC = Path('.')
sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
import structure as st  # noqa: E402
oc, ec = st.oc, st.ec
OUT = OC / 'final_ours/edm2/poster/png'
CLS = [88, 207, 980, 437]
N = 24
KS = [0, 8, 16, 24]


def save(enc, lat: torch.Tensor, tag: str) -> None:
    img = ec.decode(enc, lat).permute(0, 2, 3, 1).cpu().numpy()
    for i, c in enumerate(CLS):
        Image.fromarray(img[i]).save(OUT / f'noise{i}_cls{c}_{tag}.png')


def main() -> None:
    ctx = oc.load_ctx(dino=False)
    net, gnet, w, enc = ctx['net'], ctx['gnet'], ctx['w'], ctx['encoder']
    noise, _ = oc.seed_inputs(net, [0, 1, 2, 3])
    labels = torch.eye(net.label_dim, device='cuda')[torch.tensor(CLS, device='cuda')]
    sig = torch.tensor(oc.rho_sigmas(N), dtype=torch.float32, device='cuda')
    with torch.no_grad():
        traj = []
        xN = oc.rollout(net, gnet, w, noise, labels, sig, torch.zeros(N, N, device='cuda'), traj=traj)
        for k in KS:
            if k < N:
                xk, dk = traj[k]
            else:
                xk, dk = xN, oc.guided(net, gnet, oc.step_w(w, N - 1), xN, sig[N], labels)
            save(enc, xk, f'euler24_x{k}')
            save(enc, dk, f'euler24_D{k}')
    print('done sigmas', [round(float(sig[k]), 4) for k in KS], flush=True)


if __name__ == '__main__':
    main()
