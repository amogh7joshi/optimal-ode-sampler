"""Poster candidates: FINAL B N4 s125 EMA (x_k, D_k, k=0..4) and Euler N=24 rho-7 (x_k, D_k at k=0,8,16,24) for 12 classes x 2 seeds, plus a contact sheet of ours D4."""
import argparse
import json
import sys
from pathlib import Path
import torch
from PIL import Image, ImageDraw
OC = Path('.')
sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
import structure as st  # noqa: E402
oc, ec = st.oc, st.ec
PA = argparse.ArgumentParser()
PA.add_argument('--out', default='cand')
PA.add_argument('--classes', default='22,130,279,323,388,417,437,948,970,973,980,992')
PA.add_argument('--seed0', type=int, default=10)
ARGS = PA.parse_args()
OUT = OC / 'final_ours/edm2/poster' / ARGS.out
OUT.mkdir(exist_ok=True)
CLASSES = [int(c) for c in ARGS.classes.split(',')]
CANDS = [(ARGS.seed0 + 2 * i + j, c) for i, c in enumerate(CLASSES) for j in (0, 1)]
N, NE, KS = 4, 24, [0, 8, 16, 24]
CHUNK = 8


def save(enc, lat: torch.Tensor, cands: list, tag: str) -> None:
    img = ec.decode(enc, lat).permute(0, 2, 3, 1).cpu().numpy()
    for i, (s, c) in enumerate(cands):
        Image.fromarray(img[i]).save(OUT / f'seed{s}_cls{c}_{tag}.png')


def render_chunk(ctx: dict, cands: list, a, B, tau, sig) -> None:
    net, gnet, w, enc = ctx['net'], ctx['gnet'], ctx['w'], ctx['encoder']
    noise, _ = oc.seed_inputs(net, [s for s, _ in cands])
    labels = torch.eye(net.label_dim, device='cuda')[torch.tensor([c for _, c in cands], device='cuda')]
    F = []
    for k in range(N + 1):
        u = a[k] * noise
        for j in range(k):
            u = u + B[k, j] * F[j]
        d = oc.guided(net, gnet, w, u, (tau[k] if k < N else a[k]).float(), labels)
        if k < N:
            F.append(d)
        save(enc, u, cands, f'x{k}')
        save(enc, d, cands, f'D{k}')
    traj = []
    xN = oc.rollout(net, gnet, w, noise, labels, sig, torch.zeros(NE, NE, device='cuda'), traj=traj)
    for k in KS:
        xk, dk = traj[k] if k < NE else (xN, oc.guided(net, gnet, oc.step_w(w, NE - 1), xN, sig[NE], labels))
        save(enc, xk, cands, f'euler24_x{k}')
        save(enc, dk, cands, f'euler24_D{k}')


def contact_sheet() -> None:
    s, cols = 256, 6
    rows = (len(CANDS) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * s, rows * (s + 18)), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, (sd, c) in enumerate(CANDS):
        r, q = divmod(i, cols)
        sheet.paste(Image.open(OUT / f'seed{sd}_cls{c}_D4.png').resize((s, s)), (q * s, r * (s + 18) + 18))
        draw.text((q * s + 4, r * (s + 18) + 3), f'seed {sd} / cls {c}', fill='black')
    sheet.save(OUT / 'contact_sheet.png')


def main() -> None:
    ctx = oc.load_ctx(dino=False)
    p = json.load(open(OC / 'final_ours/edm2/controls/finB_N4_s125_ema.json'))
    a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device='cuda') for k in ('a', 'B', 'tau'))
    sig = torch.tensor(oc.rho_sigmas(NE), dtype=torch.float32, device='cuda')
    with torch.no_grad():
        for i in range(0, len(CANDS), CHUNK):
            render_chunk(ctx, CANDS[i:i + CHUNK], a, B, tau, sig)
    contact_sheet()
    print('done', len(CANDS), flush=True)


if __name__ == '__main__':
    main()
