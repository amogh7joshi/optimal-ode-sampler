import sys, json
from pathlib import Path
import torch
OC = Path('.')
OUT = OC / 'final_ours/poster_samples_rand48'
sys.path.insert(0, str(OUT / 'scripts'))
sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
import structure as st  # noqa
import gas_edm2 as ge  # noqa
import solvers_edm2 as se  # noqa
from poster_common import CLASSES, CAP, CHUNK, SEED_RULE, pick, classify_record, save_png, vgg_probs
oc, ec = st.oc, st.ec
gi = ec.gi
CTL = OC / 'final_ours/edm2/controls/finB_N4_s123_ema.json'
ctx = oc.load_ctx(dino=False)
net, gnet, w, enc = ctx['net'], ctx['gnet'], ctx['w'], ctx['encoder']
inc = ec.dnnlib.util.construct_class_by_name(**ec.cm.metric_specs['fid'].detector_kwargs).model.cuda().eval()
onehot = lambda cs: torch.eye(net.label_dim, device='cuda')[torch.tensor(cs, device='cuda')]


@torch.no_grad()
def teacher(seeds, cls):
    rnd = gi.StackedRandomGenerator('cuda', seeds)
    noise = rnd.randn([len(seeds), net.img_channels, net.img_resolution, net.img_resolution], device='cuda')
    lat = gi.edm_sampler(net=net, noise=noise, labels=onehot([cls] * len(seeds)), gnet=gnet, guidance=w, randn_like=rnd.randn_like, num_steps=oc.TEACHER_STEPS)
    return lat


@torch.no_grad()
def probs_of(img):
    return torch.softmax(inc(img.cuda())[:, 1:1001].double(), 1).cpu()


chosen, sel = {}, {}
for c in CLASSES:
    recs, refimg = [], {}
    for s0 in range(0, CAP, CHUNK):
        seeds = list(range(s0, s0 + CHUNK))
        img = ec.decode(enc, teacher(seeds, c))
        recs += classify_record(vgg_probs(img), seeds, c)
        for i, s in enumerate(seeds):
            refimg[s] = img[i]
        if any(r['top1'] == c for r in recs):
            break
    r, mode, rej = pick(recs, c)
    chosen[c] = r['seed']
    sel[c] = dict(seed=r['seed'], mode=mode, chosen=r, rejected=rej)
    print('class', c, 'seed', r['seed'], mode, r, flush=True)
    save_png(refimg[r['seed']], OUT / f'edm2_ref_seed{r["seed"]}_cls{c}.png')

seeds = [chosen[c] for c in CLASSES]
rnd = gi.StackedRandomGenerator('cuda', seeds)
noise, _ = oc.seed_inputs(net, seeds)
labels = onehot(CLASSES)
p = json.load(open(CTL))
a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device='cuda') for k in ('a', 'B', 'tau'))
N = 4


@torch.no_grad()
def ours():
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


def dump(lat, tag):
    img = ec.decode(enc, lat)
    for i, c in enumerate(CLASSES):
        save_png(img[i], OUT / f'edm2_{tag}_seed{seeds[i]}_cls{c}.png')


with torch.no_grad():
    dump(se.make_hook('ipndm_poly7', 4)(net, noise, labels, gnet, w, rnd.randn_like), 'ipndm')
    gs = ge.load_student(ctx, 'gas_A_N4')
    dump(ge.student_hook(gs)(net, noise, labels, gnet, w, None), 'gas')
    dump(ours(), 'ours')
cfg = gi.config_presets[oc.PRESET]
man = dict(model='edm2', preset=oc.PRESET, net=str(cfg.net), gnet=str(cfg.get('gnet')), guidance_w=float(w), classes=CLASSES, seeds={str(c): chosen[c] for c in CLASSES},
           seed_rule=SEED_RULE, noise_rule='noise = gi.StackedRandomGenerator(device,[seed]).randn(...) exactly as ec.sample / the 50k eval; class label forced (eval draws labels randomly)',
           classifier='torchvision VGG16 IMAGENET1K_V1 (vgg16-397923af.pth), 224 bilinear antialias, ImageNet mean/std, softmax over the standard 1000-class order',
           selection=sel, methods=dict(ref=dict(sampler='EDM2 Heun, 64 steps (127 guided NFE; the 63-step Heun teacher of oc_edm2 TEACHER), rho 7', nfe=127),
                                      ipndm=dict(sampler='ipndm_poly7 (solvers_edm2 make_hook, order 4, polynomial rho 7)', nfe=4),
                                      gas=dict(sampler='gas_A_N4 student (gas_edm2.load_student/student_hook)', nfe=4, checkpoint=str(ge.OUT / 'gas_A_N4.pt')),
                                      ours=dict(sampler='FINAL B tableau N=4 rollout (render.py)', nfe=4, control=str(CTL.resolve()))))
json.dump(man, open(OUT / 'manifest_edm2.json', 'w'), indent=1)
print('done', flush=True)
