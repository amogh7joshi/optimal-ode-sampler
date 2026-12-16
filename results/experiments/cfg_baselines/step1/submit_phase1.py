"""Phase 1: one job per cell, FID-10k (val noise, no DINO) at each of the 5 guidance scales. Run from the repo root; writes jobs_phase1.json."""
import json
import math
import subprocess
import sys

from cells import GRID, HERE, ROOT, cells

PY = "/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python"
dry = "--dry-run" in sys.argv
jobs = {}
for c in cells():
    n, f = c["nfe"], 1.0 if c["model"] == "sit" else 1.7
    minutes = math.ceil(5 * (196 + 27 * (n - 4)) * f * 1.5 / 60) + 3  # measured SiT N4 10k 196 s, +27 s per NFE; FlowDCN 1.7x (measured 333 s at N4)
    cmds = []
    for g in GRID:
        out = HERE / "scores" / f"{c['name']}_10k_g{g}.json"
        cmds.append(f"[ -s {out} ] || {PY} scripts/evaluate.py --model {c['model']} {c['args']} --noise val --count 10000 --no-dino --guidance {g} --out {out}")
    log = HERE / "logs" / f"p1_{c['name']}.log"
    script = "set -e; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=third_party/pot:$PYTHONPATH; " + "; ".join(cmds)
    cmd = ["sbatch", "--parsable", "-A", "fheide", "--gres=gpu:1", "--cpus-per-task=8", "--mem=20G", "-t", str(minutes), "-J", f"s1_{c['name']}"[:60],
           f"--output={log}", f"--error={log}", f"--chdir={ROOT}", "--wrap", script]
    if dry:
        print(" ".join(cmd[:12]), minutes)
        continue
    jobs[c["name"]] = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
if not dry:
    (HERE / "jobs_phase1.json").write_text(json.dumps(jobs, indent=1))
    print(",".join(jobs.values()))
