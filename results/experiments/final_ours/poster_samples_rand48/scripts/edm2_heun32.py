"""Follow-up: EDM2 Heun 32 steps (63 NFE, EDM2 default; the table's reference) for the seed/class pairs chosen by 5365381 (seed rule applied to the 127-NFE teacher). Renames the 127-NFE refs to edm2_ref127_*."""
import json
import sys
from pathlib import Path
import torch
OC = Path('.')
OUT = OC / 'final_ours/poster_samples_rand48'
sys.path.insert(0, str(OUT / 'scripts'))
sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
import structure as st  # noqa: E402
from poster_common import CLASSES, save_png  # noqa: E402
oc, ec = st.oc, st.ec
gi = ec.gi


def main() -> None:
    man = json.load(open(OUT / 'manifest.json'))
    seeds = [int(man['edm2']['seeds'][str(c)]) for c in CLASSES]
    ctx = oc.load_ctx(dino=False)
    net, gnet, w, enc = ctx['net'], ctx['gnet'], ctx['w'], ctx['encoder']
    labels = torch.eye(net.label_dim, device='cuda')[torch.tensor(CLASSES, device='cuda')]
    rnd = gi.StackedRandomGenerator('cuda', seeds)
    noise = rnd.randn([len(seeds), net.img_channels, net.img_resolution, net.img_resolution], device='cuda')
    with torch.no_grad():
        lat = gi.edm_sampler(net=net, noise=noise, labels=labels, gnet=gnet, guidance=w, randn_like=rnd.randn_like, num_steps=32)
        img = ec.decode(enc, lat)
    for s, c, im in zip(seeds, CLASSES, img):
        old = OUT / f'edm2_ref_seed{s}_cls{c}.png'
        if old.exists():
            old.rename(OUT / f'edm2_ref127_seed{s}_cls{c}.png')
        save_png(im, OUT / f'edm2_ref_seed{s}_cls{c}.png')
    m = man['edm2']['methods']
    m['ref127'] = dict(m['ref'], note='seed rule was applied to this 127-NFE teacher reference')
    m['ref'] = dict(sampler='EDM2 Heun, 32 steps (63 guided NFE, EDM2 default; table reference FID 2.29), rho 7, same noise/labels', nfe=63)
    man['edm2']['seed_rule_reference'] = 'ref127 (Heun 64 steps, 127 NFE); ref (63 NFE) rendered afterwards for the same pairs'
    json.dump(man, open(OUT / 'manifest.json', 'w'), indent=1)
    print('done', seeds, flush=True)


if __name__ == '__main__':
    main()
