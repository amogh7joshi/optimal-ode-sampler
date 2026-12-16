"""Write and submit the item-3 validation and STEP 2 jobs (one sbatch per run: train from scratch, then evaluate). python submit_all.py [--dry]"""
import subprocess, sys
from pathlib import Path
ROOT = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler"); R = "results/experiments/cfg_baselines"
PY = "/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python"
g_tag = lambda g: str(g).replace(".", "p")
jobs = []
def job(name, wall, body):
    s = ROOT / R / "scripts" / "jobs" / f"{name}.sh"; s.parent.mkdir(exist_ok=True)
    s.write_text(f"#!/bin/bash\ncd {ROOT}\nexport PYTHONPATH=third_party/pot:$PYTHONPATH\nset -e\n" + body)
    jobs.append((name, wall, s))
def run(method, g, nfe, seed, folder, evals):
    base = f"{R}/{folder}/sitcfg{g_tag(g)}_{nfe}steps_{method}_adapter_seed{seed}"
    b = f"{PY} scripts/train_baseline.py --model sit_cfg{g} --method {method} --nfe {nfe} --seed {seed} --out {base}.json\n"
    for e in evals:
        b += f"{PY} scripts/evaluate.py --model sit_cfg{e} --control {base}.json --guidance {e} --out {base}_eval{g_tag(e)}.json\n"
    return b
for nfe, wall in ((4, "07:00:00"), (6, "07:30:00")):
    for seed in (123, 124, 125):
        job(f"val_dss_g1.0_N{nfe}_s{seed}", wall, run("dss", 1.0, nfe, seed, "dss_validation", [1.375]))
for g in (1.375, 2.0):
    for seed in (123, 124, 125):
        job(f"step2_dss_g{g}_N4_s{seed}", "10:30:00", run("dss", g, 4, seed, "step2", [1.375, 2.0]))
        job(f"step2_ld3_g{g}_N4_s{seed}", "01:30:00", run("ld3", g, 4, seed, "step2", [1.375, 2.0]))
b = ""
for nfe in (4, 6):
    c = f"{R}/dss_validation/official_recipe_N{nfe}"
    b += f"{PY} {R}/scripts/convert_official_dss.py {nfe} {c}.json\n{PY} scripts/evaluate.py --model sit_cfg1.375 --control {c}.json --guidance 1.375 --out {c}_eval1p375.json\n"
job("val_official_dss_N4_N6", "01:45:00", b)
ids = []
for name, wall, s in jobs:
    cmd = ["sbatch", "-A", "fheide", "--gres=gpu:1", "--cpus-per-task=8", "--mem=24G", "-t", wall, "-J", name[:30], f"--output={R}/logs/{name}.log", f"--error={R}/logs/{name}.log", str(s)]
    if "--dry" in sys.argv: print(" ".join(cmd)); continue
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip(); print(name, out); ids.append(out.split()[-1])
print(",".join(ids))
