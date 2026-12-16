"""EDM2 audit: class adherence (Inception Score with the FID Inception net + ResNet-50 top-1 vs intended label), labelled panels, verify.json/README."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edm2_common as ec  # noqa: E402
import oc_edm2 as oc  # noqa: E402
import solvers_edm2 as se  # noqa: E402

X = ec.X
V = X / 'verify'
os.environ.setdefault('TORCH_HOME', str(X / 'cache' / 'torch'))
import torchvision  # noqa: E402

ARMS = {'teacher_heun63': ('teacher', None), 'ours_mmd_N4': ('ctl', 'mmd_N4'), 'ours_mmd_N6': ('ctl', 'mmd_N6'), 'ours_mse_N4': ('ctl', 'mse_N4'),
        'gits_ipndm_N4': ('sol', ('gits_ipndm', 4)), 'gits_ipndm_N6': ('sol', ('gits_ipndm', 6)), 'ipndm_poly7_N4': ('sol', ('ipndm_poly7', 4)),
        'ipndm_poly7_N6': ('sol', ('ipndm_poly7', 6)), 'euler_poly7_N4': ('sol', ('euler_poly7', 4))}
N4_ROWS = ['teacher_heun63', 'ours_mmd_N4', 'ours_mse_N4', 'gits_ipndm_N4', 'ipndm_poly7_N4', 'euler_poly7_N4']
N6_ROWS = ['ours_mmd_N6', 'gits_ipndm_N6']


def make_sampler(arm, net, gnet, guidance, device='cuda'):
    """Returns f(seeds) -> (latents, labels) for an arm name."""
    kind, spec = ARMS[arm]
    if kind == 'teacher':
        return lambda s: ec.sample(ec.gi.edm_sampler, net, gnet, s, guidance, device, num_steps=32)
    if kind == 'ctl':
        ctl = oc.load_control(spec, device)[1]
        return lambda s: ec.sample(oc.ctl_hook, net, gnet, s, guidance, device, control=ctl)
    hook = se.make_hook(*spec)
    return lambda s: ec.sample(hook, net, gnet, s, guidance, device)


class Judges:
    """FID Inception softmax probs (StyleGAN3 IS convention) and ResNet-50 V2 top-1 logits."""

    def __init__(self, device='cuda'):
        self.inc = ec.dnnlib.util.construct_class_by_name(**ec.cm.metric_specs['fid'].detector_kwargs).model.to(device).eval()
        self.rn = torchvision.models.resnet50(weights='IMAGENET1K_V2').to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, imgs):
        out = self.inc(imgs, no_output_bias=True).float()
        probs = out if torch.allclose(out.sum(1), torch.ones_like(out.sum(1)), atol=1e-2) else out.softmax(1)
        x = F.interpolate(imgs.float() / 255, size=(232, 232), mode='bilinear', antialias=True)
        x = (x[:, :, 4:228, 4:228] - self.mean) / self.std
        return probs.cpu(), self.rn(x).argmax(1).cpu()


def run_adherence(arm, start, n, out, batch=32, device='cuda'):
    t0 = time.time()
    net, gnet, enc, guidance = ec.load_nets(se.PRESET, device)
    f = make_sampler(arm, net, gnet, guidance, device)
    j = Judges(device)
    P, T, L = [], [], []
    for i in range(0, n, batch):
        lat, lab = f(list(range(start + i, start + min(i + batch, n))))
        p, t = j(ec.decode(enc, lat))
        P.append(p)
        T.append(t)
        L.append(lab.argmax(1).cpu())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, probs=torch.cat(P).numpy(), top1=torch.cat(T).numpy(), labels=torch.cat(L).numpy())
    print(json.dumps({'arm': arm, 'start': start, 'n': n, 's_per_1k': (time.time() - t0) / n * 1000, 'total_s': time.time() - t0}), flush=True)


def inception_score(p, splits=10):
    vals = []
    for c in np.array_split(p.astype(np.float64), splits):
        py = c.mean(0, keepdims=True)
        vals.append(np.exp((c * (np.log(c + 1e-12) - np.log(py + 1e-12))).sum(1).mean()))
    return float(np.mean(vals)), float(np.std(vals))


def summarize(arm, files):
    d = [np.load(f) for f in files]
    p = np.concatenate([x['probs'] for x in d])
    top1, lab = np.concatenate([x['top1'] for x in d]), np.concatenate([x['labels'] for x in d])
    m, s = inception_score(p)
    return {'n': int(len(lab)), 'is_mean': m, 'is_std': s, 'resnet50_top1_acc': float((top1 == lab).mean())}


def run_summary(prefix):
    res = {}
    for arm in ARMS:
        files = sorted(V.glob(f'tmp/{prefix}_{arm}_*.npz'))
        if files:
            res[arm] = summarize(arm, files)
    return res


def panel_seeds(device='cuda'):
    """First seed in each of 8 equal bins of the class index range, so classes are diverse and fixed."""
    rnd = ec.gi.StackedRandomGenerator(device, list(range(400)))
    lab = rnd.randint(1000, size=[400], device=device).cpu().numpy()
    return [int(np.argmax((lab // 125) == b)) for b in range(8)], lab


def run_panel(arms, out_prefix, device='cuda'):
    seeds, lab = panel_seeds(device)
    names = torchvision.models.ResNet50_Weights.IMAGENET1K_V2.meta['categories']
    net, gnet, enc, guidance = ec.load_nets(se.PRESET, device)
    tiles = {}
    for arm in arms:
        lat, _ = make_sampler(arm, net, gnet, guidance, device)(seeds)
        tiles[arm] = ec.decode(enc, lat).permute(0, 2, 3, 1).cpu().numpy()
    save_panels(tiles, seeds, [names[lab[s]] for s in seeds], out_prefix)


def save_panels(tiles, seeds, cls, out_prefix):
    for name, rows in [('N4', N4_ROWS), ('N6', ['teacher_heun63'] + N6_ROWS)]:
        rows = [r for r in rows if r in tiles]
        if len(rows) < 2:
            continue
        T, LW, H = 256, 150, 34
        img = Image.new('RGB', (LW + 8 * T, H + len(rows) * T), 'white')
        dr = ImageDraw.Draw(img)
        for c, (s, cn) in enumerate(zip(seeds, cls)):
            dr.text((LW + c * T + 4, 4), f'seed {s}', fill='black')
            dr.text((LW + c * T + 4, 18), cn[:36], fill='black')
        for r, arm in enumerate(rows):
            dr.text((4, H + r * T + T // 2), arm, fill='black')
            for c in range(8):
                img.paste(Image.fromarray(tiles[arm][c]).resize((T, T), Image.BICUBIC), (LW + c * T, H + r * T))
        img.save(f'{out_prefix}_{name}.png')


def run_final():
    """Collects convergence rows and adherence summaries into verify.json and README.md with rule-based verdicts."""
    rows = [json.loads(l) for l in open(X / 'results.jsonl') if l.strip()]
    conv = {}
    for r in rows:
        if r.get('method') in ('euler_poly7', 'ipndm_poly7', 'dpmpp3m_poly7', 'unipc3_poly7') and r.get('nfe') in (20, 32) and 'pop' not in r:
            conv[f"{r['method']}_N{r['nfe']}"] = {'fid': r['fid'], 'fd_dinov2': r['fd_dinov2'], 'n': r['n']}
    adh = run_summary('adh')
    json.dump({'convergence_teacher_fid': 2.289, 'convergence': conv, 'adherence': adh}, open(V / 'verify.json', 'w'), indent=1)
    solvers_ok = {k: v['fid'] for k, v in conv.items() if not k.startswith('euler') and k.endswith('N32')}
    bad = [k for k, v in solvers_ok.items() if v > 2.6]
    t = adh.get('teacher_heun63', {})
    ours = [a for a in adh if a.startswith('ours')]
    others = [a for a in adh if a.startswith(('gits', 'ipndm'))]
    flag = [a for a in ours if t and others and adh[a]['resnet50_top1_acc'] < min(adh[o]['resnet50_top1_acc'] for o in others) - 0.03]
    lines = ['1. Baseline convergence (NFE 20/32, 50k): ' + json.dumps({k: round(v['fid'], 2) for k, v in conv.items()}),
             '   Verdict: ' + ('BASELINE HOOKS SUSPECT, plateau > 2.6: ' + ','.join(bad) if bad else 'solvers at NFE 32 within 2.6 of teacher 2.29 (check numbers)'),
             '2. Class adherence (10k, seeds 0-9999): ' + json.dumps({a: (round(v['is_mean'], 1), round(v['resnet50_top1_acc'], 3)) for a, v in adh.items()}) + ' (IS, top1)',
             '   Verdict: ' + ('FLAG ours has clearly lower top-1 than GITS/iPNDM and teacher: ' + ','.join(flag) if flag else 'ours top-1 not clearly below baselines'),
             '3. Panels: verify/panel_N4.png, panel_N6.png (rows = methods, columns = seeds with class names); judge by eye.']
    (V / 'README.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['adh', 'panel', 'final'])
    p.add_argument('--arm')
    p.add_argument('--arms')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--n', type=int, default=5000)
    p.add_argument('--out')
    a = p.parse_args()
    if a.cmd == 'adh':
        run_adherence(a.arm, a.start, a.n, a.out)
    elif a.cmd == 'panel':
        run_panel(a.arms.split(','), a.out)
    else:
        run_final()


if __name__ == '__main__':
    main()
