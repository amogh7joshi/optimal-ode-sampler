import os, sys, json
from pathlib import Path
os.environ['SIT_GUIDANCE'] = 'g1375c4'
OC = Path('.')
OUT = OC / 'final_ours/poster_samples_rand48'
for d in ('final_ours/poster_samples_rand48/scripts', 'sit_xl2/final_ours/scripts', 'sit_xl2/bench/scripts', 'sit_xl2/sota/scripts', 'sit_xl2/scripts', 'sit_xl2/adm_eval/scripts', 'sit_xl2/distribution/scripts', 'flowdcn/scripts'):
    sys.path.insert(0, str(OC / d))
import torch
import final_flow as ff  # noqa
import gen_arm as ga  # noqa
from adm_common import adm_activations, make_evaluator  # noqa
from poster_common import CLASSES, CAP, CHUNK, SEED_RULE, pick, classify_record, save_png, vgg_probs
sc = ff.sc
CFG = 1.375
CTL = OC / 'final_ours/sit/controls/B_N4_s123_ema.json'
net, vae = sc.load_model(), sc.load_vae()
noise_all, y_all = sc.make_pairs(20, 50000, balanced=True)
ev = make_evaluator()
idx = lambda s, c: s * 1000 + c


def batch(seeds, c):
    ii = [idx(s, c) for s in seeds]
    assert all(int(y_all[i]) == c for i in ii)
    return noise_all[ii].cuda(), y_all[ii].cuda()


@torch.no_grad()
def render(kind, seeds, cs):
    ii = [idx(s, c) for s, c in zip(seeds, cs)]
    x, y = noise_all[ii].cuda(), y_all[ii].cuda()
    if kind == 'ref':
        z = ga.multistep(net, x, y, *ga.arm_spec('euler_N250'), CFG, True)
    elif kind == 'unipc3':
        z = ga.run_solver(net, x, y, 'unipc3', 4, CFG, True)
    else:
        p = json.load(open(CTL))
        a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device='cuda') for k in ('a', 'B', 'tau'))
        z = ff.tab_rollout(sc.velocity, net, x, y, a, B, tau)
    return sc.decode(vae, z.float().cpu())


chosen, sel = {}, {}
for c in CLASSES:
    recs, refimg = [], {}
    for s0 in range(0, CAP, CHUNK):
        seeds = list(range(s0, s0 + CHUNK))
        img = render('ref', seeds, [c] * len(seeds))
        recs += classify_record(vgg_probs(img), seeds, c)
        for i, s in enumerate(seeds):
            refimg[s] = img[i]
        if any(r['top1'] == c for r in recs):
            break
    r, mode, rej = pick(recs, c)
    chosen[c] = r['seed']
    sel[c] = dict(seed=r['seed'], noise_index=idx(r['seed'], c), mode=mode, chosen=r, rejected=rej)
    print('class', c, 'seed', r['seed'], mode, r, flush=True)
    save_png(refimg[r['seed']], OUT / f'sit_ref_seed{r["seed"]}_cls{c}.png')

seeds = [chosen[c] for c in CLASSES]
for kind in ('unipc3', 'ours'):
    img = render(kind, seeds, CLASSES)
    for i, c in enumerate(CLASSES):
        save_png(img[i], OUT / f'sit_{kind}_seed{seeds[i]}_cls{c}.png')
man = dict(model='sit', checkpoint=str(Path(sc.CKPT).resolve()), vae='stabilityai/sd-vae-ft-ema', cfg=CFG, cfg_mode='all-channel (uniform guided velocity, SIT_GUIDANCE g1375c4)', classes=CLASSES,
           seeds={str(c): chosen[c] for c in CLASSES}, seed_rule=SEED_RULE,
           noise_rule='noise_index = seed*1000 + class into sit_common.make_pairs(20, 50000, balanced=True) (the 50k eval set, y = index % 1000), so seed S class C is eval pair S*1000+C',
           classifier='torchvision VGG16 IMAGENET1K_V1 (vgg16-397923af.pth), 224 bilinear antialias, ImageNet mean/std, softmax over the standard 1000-class order',
           selection=sel, methods=dict(ref=dict(sampler='Euler uniform t, 250 steps (gen_arm euler_N250)', nfe=250), unipc3=dict(sampler='diffusers UniPC order 3 bh2 flow sigmas (gen_arm unipc3_N4)', nfe=4),
                                      ours=dict(sampler='final_flow.tab_rollout, output x_f = y/(1+a_N)', nfe=4, control=str(CTL.resolve()))))
json.dump(man, open(OUT / 'manifest_sit.json', 'w'), indent=1)
print('done', flush=True)
