import os, sys, json
from pathlib import Path
os.environ['SIT_GUIDANCE'] = 'g1375c4'
OC = Path('.')
POS = OC / 'final_ours/poster_samples_obj48'
OUT = OC / 'final_ours/poster_cls901'
for d in ('final_ours/poster_cls901/scripts', 'sit_xl2/final_ours/scripts', 'sit_xl2/bench/scripts', 'sit_xl2/sota/scripts', 'sit_xl2/scripts', 'sit_xl2/adm_eval/scripts', 'sit_xl2/distribution/scripts', 'flowdcn/scripts'):
    sys.path.insert(0, str(OC / d))
import numpy as np
import torch
import final_flow as ff  # noqa
import gen_arm as ga  # noqa
from panel import save_png, make_panel
from PIL import Image
sc = ff.sc
CFG = 1.375
CLASSES = [901]
CTL = OC / 'final_ours/sit/controls/B_N4_s123_ema.json'
net, vel = ff.load_net('sit')
vae = sc.load_vae()
noise_all, y_all = sc.make_pairs(20, 50000, balanced=True)
p = json.load(open(CTL))
a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device='cuda') for k in ('a', 'B', 'tau'))
aN = float(a[-1])
rel = lambda x, y: float((x.double() - y.double()).norm() / y.double().norm())
rep = dict(control=str(CTL), a_N=aN, t_N=1 / (1 + aN), sc_GUIDANCE=sc.GUIDANCE, ckpt=str(sc.CKPT), ff_is_sc_velocity=bool(vel is sc.velocity))
man = json.load(open(POS / 'manifest_sit.json'))
pseeds = [man['seeds'][str(c)] for c in CLASSES]
ii = [s * 1000 + c for s, c in zip(pseeds, CLASSES)]
rep['A_y_matches_class'] = [int(y_all[i]) for i in ii]


@torch.no_grad()
def ours(idx):
    z = ff.tab_rollout(sc.velocity, net, noise_all[idx].cuda(), y_all[idx].cuda(), a, B, tau)
    return z


@torch.no_grad()
def den(z, y):
    t = 1 / (1 + aN)
    return z + (1 - t) * sc.velocity(net, z, t, y)


with torch.no_grad():
    z_poster = ours(ii)
    # eval path: ff.gen batches of 125 over the contiguous shard slice; take the same rows from inside those chunks
    z_eval = []
    for i in ii:
        s0 = (i // 125) * 125
        chunk = torch.arange(s0, s0 + 125)
        z_eval.append(ours(chunk)[i - s0:i - s0 + 1].cpu())
    z_eval = torch.cat(z_eval)
rep['A_rel_L2_latent_evalchunk125_vs_poster'] = rel(z_eval, z_poster.cpu())
rep['A_per_item_rel'] = [rel(z_eval[k], z_poster.cpu()[k]) for k in range(len(CLASSES))]
img = sc.decode(vae, z_poster.float().cpu())
rep['A_mean_abs_pixdiff_vs_saved_poster_png'] = [float(np.abs(np.asarray(Image.open(POS / f'sit_ours_seed{s}_cls{c}.png')).astype(np.int16) - np.asarray(img[k].permute(1, 2, 0)).astype(np.int16)).mean()) for k, (s, c) in enumerate(zip(pseeds, CLASSES))]
SEEDS = list(range(48))
methods = ['ref', 'ours', 'ours_den', 'unipc3']
imgs = {m: {c: {} for c in CLASSES} for m in methods}
stats = {}
for c in CLASSES:
    idx = [s * 1000 + c for s in SEEDS]
    x, y = noise_all[idx].cuda(), y_all[idx].cuda()
    assert (y == c).all()
    with torch.no_grad():
        lats = dict(ref=ga.multistep(net, x, y, *ga.arm_spec('euler_N250'), CFG, True), unipc3=ga.run_solver(net, x, y, 'unipc3', 4, CFG, True))
        lats['ours'] = ours(idx)
        lats['ours_den'] = den(lats['ours'], y)
        for m in methods:
            im = sc.decode(vae, lats[m].float().cpu())
            (OUT / 'sit' / m).mkdir(parents=True, exist_ok=True)
            for k, s in enumerate(SEEDS):
                imgs[m][c][s] = im[k]
                save_png(im[k], OUT / 'sit' / m / f'seed{s}_cls{c}.png')
        for m in ('ours', 'ours_den', 'unipc3'):
            stats.setdefault(m, []).append(rel(lats[m], lats['ref']))
    for p0 in range(0, len(SEEDS), 16):
        make_panel({m: imgs[m][c] for m in methods}, methods, SEEDS[p0:p0 + 16], c, OUT / f'panel_sit_cls{c}_{p0 // 16}.png', 160)
rep['C_mean_rel_L2_latent_vs_ref'] = {m: float(np.mean(v)) for m, v in stats.items()}
json.dump(rep, open(OUT / 'check_sit.json', 'w'), indent=1)
print(json.dumps(rep, indent=1), flush=True)
print('done', flush=True)
