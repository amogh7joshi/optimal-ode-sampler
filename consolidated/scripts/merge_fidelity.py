"""Merge fidelity_parts/{sit_N*.json,edm.json} into consolidated/fidelity.json."""
import glob
import json

K = 'consolidated'
out = {'sit_g1375c4': {}, 'edm_cifar10': {}}
for f in sorted(glob.glob(f'{K}/fidelity_parts/sit_N*.json')):
    out['sit_g1375c4'].update(json.load(open(f)))
out['edm_cifar10'] = json.load(open(f'{K}/fidelity_parts/edm.json'))
out['note'] = 'terminal MSE (mean over elements) to the high-accuracy reference on 1000 held-out test noises; SiT: latent space, dopri5 tol 1e-5, CFG 1.375 on all channels; EDM: pixel space [-1,1], Heun 500 steps'
json.dump(out, open(f'{K}/fidelity.json', 'w'), indent=1)
print({k: len(v) for k, v in out.items() if isinstance(v, dict)})
