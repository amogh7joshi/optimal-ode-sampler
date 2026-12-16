"""Self-continuing GS/GAS budget-A chain: after a training link, submit the next link if the student is not done (30k official iterations), else submit its 50k eval shards.

usage (from the repo root): python -I .../gas_next.py <mode> <budget> <nfe>
"""
import subprocess
import sys
import time

import torch

sys.path.insert(0, 'edm2_img512/scripts')

from submit_gas import PY, REPO, SCRIPT, X, eval_jobs, sbatch


def submit_retry(fn, name, tries=8):
    for k in range(tries):
        try:
            return fn()
        except subprocess.CalledProcessError as e:
            print(f'{name}: sbatch refused ({e.stderr.strip()}); retry {k + 1}/{tries} in 60 s', flush=True)
            time.sleep(60)
    open(f'{REPO}/{X}/gas/{name}.NEEDS_CONTINUATION', 'w').write('sbatch refused; rerun gas_next.py by hand\n')
    raise SystemExit(f'{name}: could not submit; wrote NEEDS_CONTINUATION marker')


def main(mode, budget, nfe):
    name = f'{mode}_{budget}_N{nfe}'
    st = torch.load(f'{REPO}/{X}/gas/{name}.pt', map_location='cpu', weights_only=False)
    if st['done']:
        ids = submit_retry(lambda: eval_jobs(name, nfe, None), name)
        print(f'{name}: done at step {st["step"]}; eval jobs {" ".join(ids)}', flush=True)
        return
    link = submit_retry(lambda: sbatch(f'gas_cont_{name}_s{st["step"]}', 40,
                  f'{SCRIPT} train --mode {mode} --budget {budget} --nfe {nfe} --cap-min 27; {PY} -I {X}/scripts/gas_next.py {mode} {budget} {nfe}'), name)
    print(f'{name}: step {st["step"]} not done; next link {link}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
