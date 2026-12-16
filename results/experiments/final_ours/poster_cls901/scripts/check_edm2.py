import sys, json
from pathlib import Path
import numpy as np
import torch
OC = Path('.')
POS = OC / 'final_ours/poster_samples_obj48'
OUT = OC / 'final_ours/poster_cls901'
sys.path.insert(0, str(POS / 'scripts'))
sys.path.insert(0, str(OUT / 'scripts'))
sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
import structure as st  # noqa
import gas_edm2 as ge  # noqa
import solvers_edm2 as se  # noqa
from panel import save_png, make_panel
oc, ec = st.oc, st.ec
gi = ec.gi
CTL = OC / 'final_ours/edm2/controls/finB_N4_s123_ema.json'
CLASSES = [901]
ctx = oc.load_ctx(dino=False)
net, gnet, w, enc = ctx['net'], ctx['gnet'], ctx['w'], ctx['encoder']
onehot = lambda cs: torch.eye(net.label_dim, device='cuda')[torch.tensor(cs, device='cuda')]
p = json.load(open(CTL))
a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device='cuda') for k in ('a', 'B', 'tau'))
rel = lambda x, y: float((x.double() - y.double()).norm() / y.double().norm())


@torch.no_grad()
def poster_ours(noise, labels, N=4):
    F = []
    for k in range(N):
        u = a[k] * noise
        for j in range(k):
            u = u + B[k, j] * F[j]
        F.append(oc.guided(net, gnet, w, u, tau[k].float(), labels))
    y = a[N] * noise
    for j in range(N):
        y = y + B[N, j] * F[j]
    return y


@torch.no_grad()
def eval_ours(seeds, cls):
    """The FID-50k path: structure.run_shard hook through ec.sample, labels forced to cls."""
    hook = lambda net, noise, labels, gnet, guidance, randn_like: st.tab_rollout(net, gnet, guidance, noise, onehot(cls), a, B, tau)
    return ec.sample(hook, net, gnet, seeds, w)


@torch.no_grad()
def teacher(seeds, labels):
    rnd = gi.StackedRandomGenerator('cuda', seeds)
    noise = rnd.randn([len(seeds), net.img_channels, net.img_resolution, net.img_resolution], device='cuda')
    return gi.edm_sampler(net=net, noise=noise, labels=labels, gnet=gnet, guidance=w, randn_like=rnd.randn_like, num_steps=oc.TEACHER_STEPS)


rep = dict(control=str(CTL), sigma_N=float(a[-1]), tau=tau.tolist(), a=a.tolist(), guidance_w=float(w))
# A: poster pairs
man = json.load(open(POS / 'manifest_edm2.json'))
pseeds = [man['seeds'][str(c)] for c in CLASSES]
n1, lab1 = oc.seed_inputs(net, pseeds)
lab1 = onehot(CLASSES)
lat_poster = poster_ours(n1, lab1)
lat_eval, evlab = eval_ours(pseeds, CLASSES)
rnd = gi.StackedRandomGenerator('cuda', pseeds)
n2 = rnd.randn([len(pseeds), net.img_channels, net.img_resolution, net.img_resolution], device='cuda')
rep['A_noise_equal'] = bool(torch.equal(n1, n2))
rep['A_rel_L2_latent_eval_vs_poster'] = rel(lat_eval, lat_poster)
rep['A_per_item_rel'] = [rel(lat_eval[i], lat_poster[i]) for i in range(len(CLASSES))]
rep['A_eval_random_label_would_be'] = [int(x) for x in evlab.argmax(1)]
img_eval = ec.decode(enc, lat_eval)
diffs = []
from PIL import Image
for i, c in enumerate(CLASSES):
    png = np.asarray(Image.open(POS / f'edm2_ours_seed{pseeds[i]}_cls{c}.png')).astype(np.int16)
    diffs.append(float(np.abs(png - np.asarray(img_eval[i].cpu().permute(1, 2, 0)).astype(np.int16)).mean()))
rep['A_mean_abs_pixdiff_vs_saved_poster_png'] = diffs
# C
SEEDS = list(range(48))
methods = ['ref', 'ours', 'ours_den', 'gas', 'ipndm']
imgs = {m: {c: {} for c in CLASSES} for m in methods}
gs = ge.load_student(ctx, 'gas_A_N4')
ghook = ge.student_hook(gs)
ihook = se.make_hook('ipndm_poly7', 4)
stats = {}
for c in CLASSES:
    for s0 in range(0, len(SEEDS), 8):
        sd = SEEDS[s0:s0 + 8]
        rnd = gi.StackedRandomGenerator('cuda', sd)
        noise = rnd.randn([len(sd), net.img_channels, net.img_resolution, net.img_resolution], device='cuda')
        lab = onehot([c] * len(sd))
        with torch.no_grad():
            lats = dict(ref=teacher(sd, lab), ours=poster_ours(noise, lab))
            lats['ours_den'] = oc.guided(net, gnet, w, lats['ours'], a[-1].float(), lab)
            lats['gas'] = ghook(net, noise, lab, gnet, w, None)
            lats['ipndm'] = ihook(net, noise, lab, gnet, w, rnd.randn_like)
            for m in methods:
                im = ec.decode(enc, lats[m])
                for i, s in enumerate(sd):
                    imgs[m][c][s] = im[i].cpu()
                    (OUT / 'edm2' / m).mkdir(parents=True, exist_ok=True)
                    save_png(im[i], OUT / 'edm2' / m / f'seed{s}_cls{c}.png')
            for m in ('ours', 'ours_den', 'gas', 'ipndm'):
                stats.setdefault(m, []).append(rel(lats[m], lats['ref']))
rep['C_mean_rel_L2_latent_vs_ref'] = {m: float(np.mean(v)) for m, v in stats.items()}
rep['C_latent_std_ours_vs_ours_den'] = None
for c in CLASSES:
    for p0 in range(0, len(SEEDS), 16):
        make_panel({m: imgs[m][c] for m in methods}, methods, SEEDS[p0:p0 + 16], c, OUT / f'panel_edm2_cls{c}_{p0 // 16}.png', 160)
json.dump(rep, open(OUT / 'check_edm2.json', 'w'), indent=1)
print(json.dumps(rep, indent=1), flush=True)
print('done', flush=True)
