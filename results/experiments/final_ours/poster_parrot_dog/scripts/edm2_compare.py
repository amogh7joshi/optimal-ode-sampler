"""EDM2-S guid-fid (512 px) counterpart of the SiT poster figures: noise from the seed exactly as ec.sample / the 50k eval, class label forced (poster EDM2 rule).
Picks: lorikeet (90) seed 10, whiskey jug (901) seeds 0 and 1 (1 = the obj48 EDM2 poster pick). Grid: ref Heun 64 steps (127 NFE) + rows ours (FINAL B s123 EMA) / GAS (gas_A) / iPNDM / DPM++3M / UniPC3 at N3-6.
Also unlabelled 512 px tiles of every cell, and a lorikeet ours-N4 options panel (seeds 0-23)."""
import os
import sys
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
OC = Path('.')
OUT = OC / 'final_ours/poster_parrot_dog/edm2'
sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
import structure as st  # noqa: E402
import gas_edm2 as ge  # noqa: E402
import solvers_edm2 as se  # noqa: E402
oc, ec = st.oc, st.ec
gi = ec.gi
PICKS = [tuple(int(v) for v in x.split(':')) for x in os.environ['PICKS'].split(',')] if os.environ.get('PICKS') else [(90, 10), (901, 0), (901, 1)]
TILES = os.environ.get('TILES', '1') == '1'
OPT = [int(v) for v in os.environ['OPT'].split(',')] if os.environ.get('OPT') else list(range(24))
NS = (3, 4, 5, 6)
METH = ['ours', 'GAS', 'iPNDM', 'DPM++3M', 'UniPC3']
ctx = oc.load_ctx(dino=False)
net, gnet, w, enc = ctx['net'], ctx['gnet'], ctx['w'], ctx['encoder']
onehot = lambda cs: torch.eye(net.label_dim, device='cuda')[torch.tensor(cs, device='cuda')]
students = {n: ge.load_student(ctx, f'gas_A_N{n}') for n in NS}


def inputs(seeds, cls):
    rnd = gi.StackedRandomGenerator('cuda', seeds)
    noise = rnd.randn([len(seeds), net.img_channels, net.img_resolution, net.img_resolution], device='cuda')
    return noise, onehot(cls), rnd


@torch.no_grad()
def ours(noise, labels, n):
    p = json.load(open(OC / f'final_ours/edm2/controls/finB_N{n}_s123_ema.json'))
    a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device='cuda') for k in ('a', 'B', 'tau'))
    return st.tab_rollout(net, gnet, w, noise, labels, a, B, tau)


@torch.no_grad()
def sample(m, n, noise, labels, rnd):
    if m == 'ref':
        return gi.edm_sampler(net=net, noise=noise, labels=labels, gnet=gnet, guidance=w, randn_like=rnd.randn_like, num_steps=oc.TEACHER_STEPS)
    if m == 'ours':
        return ours(noise, labels, n)
    if m == 'GAS':
        return ge.student_hook(students[n])(net, noise, labels, gnet, w, None)
    arm = dict(iPNDM='ipndm_poly7', **{'DPM++3M': 'dpmpp3m_poly7', 'UniPC3': 'unipc3_poly7'})[m]
    return se.make_hook(arm, n)(net, noise, labels, gnet, w, rnd.randn_like)


def label(im, text, size):
    t = Image.fromarray(im).resize((size, size), Image.LANCZOS)
    d = ImageDraw.Draw(t)
    if text:
        d.rectangle([0, 0, 7 * len(text) + 6, 14], fill=(0, 0, 0))
        d.text((3, 1), text, fill=(255, 255, 0))
    return np.asarray(t)


def to_np(lat):
    return ec.decode(enc, lat).permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)


(OUT / 'tiles').mkdir(parents=True, exist_ok=True)
names = {90: 'lorikeet', 901: 'whiskey_jug'}
T = 160
for c, s in PICKS:
    noise, labels, rnd = inputs([s], [c])
    cells = {('ref', None): to_np(sample('ref', None, noise, labels, rnd))[0]}
    for m in METH:
        for n in NS:
            cells[(m, n)] = to_np(sample(m, n, noise, labels, inputs([s], [c])[2]))[0]
    for (m, n), im in (cells.items() if TILES else []):
        Image.fromarray(im).save(OUT / 'tiles' / (f'cls{c}_seed{s}_ref127.png' if n is None else f'cls{c}_seed{s}_{m.lower().replace("+", "p")}_N{n}.png'))
    blank = np.full((512, 512, 3), 255, np.uint8)
    rows = [np.concatenate([label(cells[('ref', None)], 'ref Heun127', T)] + [label(blank, f'N={n}', T) for n in NS], axis=1)]
    rows += [np.concatenate([label(blank, m, T)] + [label(cells[(m, n)], f'{m} N{n}', T) for n in NS], axis=1) for m in METH]
    Image.fromarray(np.concatenate(rows, axis=0)).save(OUT / f'grid_edm2_cls{c}_{names[c]}_seed{s}.png')
    print('done', c, s, flush=True)
for b in range(0, len(OPT), 24):
    seeds = OPT[b:b + 24]
    noise, labels, rnd = inputs(seeds, [90] * len(seeds))
    img = to_np(ours(noise, labels, 4))
    tiles = [label(im, f'seed {s}', 256) for s, im in zip(seeds, img)]
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % 6)
    Image.fromarray(np.concatenate([np.concatenate(tiles[r * 6:(r + 1) * 6], axis=1) for r in range(len(tiles) // 6)], axis=0)).save(OUT / f'options_edm2_ours_N4_cls90_lorikeet_seeds{seeds[0]}-{seeds[-1]}.png')
json.dump(dict(model='EDM2-S guid-fid (edm2-img512-s-guid-fid)', noise='gi.StackedRandomGenerator(cuda,[seed]).randn, class label forced', picks=PICKS, ref='EDM2 Heun 64 steps (127 NFE), rho 7',
               rows=dict(ours='final_ours/edm2/controls/finB_N{n}_s123_ema.json', GAS='edm2_img512/gas/gas_A_N{n}.pt', iPNDM='ipndm_poly7', **{'DPM++3M': 'dpmpp3m_poly7', 'UniPC3': 'unipc3_poly7'})), open(OUT / 'manifest.json', 'w'), indent=1)
print('done all', flush=True)
