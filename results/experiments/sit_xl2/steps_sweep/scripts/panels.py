"""One sample panel per step count: rows = exact dopri5 reference, UniPC-3, DSS (published, where it exists), ours fidelity, ours fidelity + distribution; same 8 noises / classes."""
import json
import os
import sys

sys.path.insert(0, 'sit_xl2/bench/scripts')

import torch
from PIL import Image, ImageDraw

from gen_arm import arm_spec, multistep
from sit_common import DEV, PANEL_CLASSES, ROOT, decode, load_model, load_vae
from sota_common import sample_sota

OUT = f'{ROOT}/steps_sweep'
NS = (2, 3, 4, 5, 10, 15)


def rows_for(n):
    rows = [('UniPC-3', f'unipc3_N{n}')]
    if str(n) in json.load(open(f'{ROOT}/dss/dss_sit_params.json'))['solvers']:
        rows.append(('DSS (published)', f'dss{n}'))
    rows.append(('DSS form, our training (fid + dist)', f'ctl_dss_N{n}_dist'))
    rows += [('ours, fidelity', f'ctl_ours3_N{n}_fid'), ('ours, fidelity + distribution', f'ctl_ours3_N{n}_dist')]
    return rows


def run(net, noise, y, arm):
    spec = arm_spec(arm)
    if isinstance(spec[0], str):
        return sample_sota(net, noise, y, 'unipc3', spec[1], 8)
    return multistep(net, noise.to(DEV), y.to(DEV), *spec, 1.5).cpu()


def save_panel(rows, n):
    label_w, head_h, s = 270, 24, 256
    canvas = Image.new('RGB', (label_w + s * len(PANEL_CLASSES), head_h + s * len(rows)), 'white')
    draw = ImageDraw.Draw(canvas)
    for j, cls in enumerate(PANEL_CLASSES):
        draw.text((label_w + s * j + 4, 5), f'class {cls}', fill='black')
    for i, (name, imgs) in enumerate(rows):
        draw.text((6, head_h + s * i + s // 2 - 6), name, fill='black')
        for j, im in enumerate(imgs):
            canvas.paste(Image.fromarray(im.permute(1, 2, 0).numpy()), (label_w + s * j, head_h + s * i))
    canvas.save(f'{OUT}/samples_{n}steps.png')


def main():
    net, vae = load_model(), load_vae()
    panel = torch.load(f'{ROOT}/refs.pt')['panel']
    ref = decode(vae, panel['ref'])
    for n in NS:
        rows = [('exact (dopri5, ~110 calls)', ref)]
        for name, arm in rows_for(n):
            with torch.no_grad():
                rows.append((name, decode(vae, run(net, panel['noise'], panel['y'], arm))))
        save_panel(rows, n)
        print('panel', n, [r[0] for r in rows], flush=True)


if __name__ == '__main__':
    main()
