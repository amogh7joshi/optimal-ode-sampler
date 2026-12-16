#!/bin/bash
# packs the classical grid into jobs of ~30 min measured (19 s per NFE per 50k + 45 s per arm), wall = 1.3x + 2 min
cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments
E=edm_cifar
python3 - <<'PY'
import subprocess
E = "edm_cifar"
grid = [2, 3, 4, 5, 6, 8, 10, 15, 20]
arms = []
for s in ["euler", "ipndm", "dpmpp3m", "dpmpp2m", "unipc3", "deis3"]:
    arms += [(f"{s}:{n}", n) for n in grid]
for s in ["heun_ds", "dpm2"]:
    arms += [(f"{s}:{n}", n) for n in [2, 4, 6, 8, 10, 20]]
arms += [(f"edm_heun:{n}", n) for n in [3, 5, 7, 9, 11, 15, 19]]
for s in ["ipndm", "dpmpp3m"]:
    arms += [(f"{s}:{n}:afs", n) for n in grid]
jobs, cur, cost = [], [], 0
for a, n in arms:
    c = 19 * n + 45
    if cur and cost + c > 1800:
        jobs.append((cur, cost)); cur, cost = [], 0
    cur.append(a); cost += c
jobs.append((cur, cost))
ids = []
for i, (cur, cost) in enumerate(jobs):
    wall = int(1.3 * cost + 120)
    log = f"/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/{E}/logs/classical_{i:02d}.log"
    cmd = ["sbatch", "--parsable", "-A", "fheide", "--gres=gpu:1", "--mem=32G", "--cpus-per-task=8", "--exclude=tiger-g06c1g4",
           f"--time={wall // 3600:02d}:{wall % 3600 // 60:02d}:00", f"--output={log}", f"--error={log}", f"--job-name=cls{i:02d}",
           "--wrap", f"cd /scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments && /scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python {E}/scripts/run_arms.py --arms {','.join(cur)}"]
    ids.append(subprocess.check_output(cmd, text=True).strip())
print(" ".join(ids))
PY
