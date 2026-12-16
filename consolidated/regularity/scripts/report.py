"""Aggregate out/*.json into README.md (model x control table)."""
import glob
import json

D = 'consolidated/regularity'
MODELS = [('sit', 'SiT-XL/2 g1375c4'), ('results/experiments/flowdcn', 'FlowDCN-XL'), ('edm2', 'EDM2-S 512 guid-fid'), ('results/experiments/cifar10', 'EDM CIFAR-10'), ('ffhq', 'EDM FFHQ-64'), ('afhqv2', 'EDM AFHQv2-64')]
CTLS = [('classical', 'Euler/DDIM N4'), ('mmd', 'our MMD N4')]
EPS = ('0.01', '0.03', '0.1')


def load(model, ctl):
    res = {}
    for f in glob.glob(f'{D}/out/{model}_{ctl}_*.json'):
        j = json.load(open(f))
        for k in ('grad', 'smooth'):
            if k in j:
                res[k] = j[k]
    return res


def med(r, key):
    return ' / '.join(f"{r['smooth'][f'{key}_eps{e}']['median']:.3g}" for e in EPS) if 'smooth' in r else 'n/a'


def main():
    rows = ['| model | control | grad SE (all) | SE (w) | SE (C) | cos(h1,h2) | Lipschitz rel, median @0.01/0.03/0.1 | Lipschitz per-unit-L2 | nonlinearity median @0.01/0.03/0.1 |', '|---|---|---|---|---|---|---|---|---|']
    for m, mn in MODELS:
        for c, cn in CTLS:
            r = load(m, c)
            g = r.get('grad')
            rows.append(f"| {mn} | {cn} | " + (f"{g['se_all']:.4f} | {g['se_w']:.4f} | {g['se_C']:.4f} | {g['cos_all']:.3f}" if g else 'n/a | n/a | n/a | n/a') +
                        f" | {med(r, 'lip_rel')} | {med(r, 'lip_abs')} | {med(r, 'nonlin')} |")
    text = ('# Feature regularity (crib section C)\n\nGradient noise: dJ/d(controls) of the unbiased cubic MMD^2 (DINOv2-B CLS, float64) vs the teacher bank on 1000 calibration noises; '
            'SE = ||g_h1 - g_h2|| / 2 / ||g_1000|| with halves of 500 (EDM2 reference 0.029 at the A4all optimum). Controls = w (step logits), C (history weights), xi when the control has it.\n\n'
            'Smoothness: phi = DINO(decode(x_N)) at 256 final states, 16 unit-norm Gaussian directions per state; perturbation d = eps * rms(x_N) * sqrt(D) * u (per-element rms eps * rms(x_N)). '
            'Lipschitz rel = ||phi(x+d) - phi(x)|| / eps; per-unit-L2 = ||phi(x+d) - phi(x)|| / ||d||; nonlinearity = ||phi(x+d) + phi(x-d) - 2 phi(x)|| / ||phi(x+d) - phi(x-d)||. Medians over 4096 pairs.\n\n' + '\n'.join(rows) + '\n')
    open(f'{D}/README.md', 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
