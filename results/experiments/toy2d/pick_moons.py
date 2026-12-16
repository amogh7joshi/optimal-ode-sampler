"""Moons nets for step 2: use the 50k-iter retrain only if BOTH flow and diffusion rk4_1000 W2 beat the 20k nets; else keep 20k."""
import json
import shutil


def main() -> None:
    old = json.load(open('base512/ref_check_all.json'))['moons']
    new = json.load(open('base512_moons50k/ref_check_all.json'))['moons']
    better = {m: new[m]['rk4_1000']['w2'] < old[m]['rk4_1000']['w2'] for m in ('flow', 'diffusion')}
    src = 'base512_moons50k' if all(better.values()) else 'base512'
    shutil.copy(f'{src}/moons/nets.pt', 'moons/nets.pt')
    rec = dict(chosen=src, better=better, **{f'{k}_{m}': {'w2': d[m]['rk4_1000']['w2'], 'sw2': d[m]['rk4_1000']['sw2']} for k, d in (('20k', old), ('50k', new)) for m in ('flow', 'diffusion')})
    json.dump(rec, open('moons/nets_choice.json', 'w'), indent=1)
    print(json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
