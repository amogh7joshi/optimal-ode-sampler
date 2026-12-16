"""Submits full-history (oc_edm family dss = all j<k, xi=0) MMD designs from DDIM init on FFHQ-64/AFHQv2-64, then 50k-FID stat shards and merge. Writes jobs.txt."""
import subprocess

ROOT = "/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments"
F = "edm_ffhq_afhq"
C = f"{F}/constrained"
PY = "/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python"
R = 0.00095
LINES = []


def sub(name, time, ds, cmd, dep=None, gpu=True, kind="afterok"):
    log = f"{ROOT}/{C}/logs/{name}.log"
    args = ["sbatch", "--parsable", "-A", "fheide", "--mem=32G", "--cpus-per-task=8", f"--time={time}", f"--job-name={name}", f"--output={log}", f"--error={log}"]
    if gpu:
        args += ["--gres=gpu:1", "--exclude=tiger-g06c1g4"]
    if dep:
        args += [f"--dependency={kind}:{dep}"] + (["--kill-on-invalid-dep=yes"] if kind == "afterok" else [])
    jid = subprocess.check_output(args + ["--wrap", f"cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DS={ds} && {cmd}"], text=True).strip()
    LINES.append(f"{jid} {name} time={time} dep={dep}")
    return jid


for ds in ["ffhq", "afhqv2"]:
    evals = []
    for n in [4, 6]:
        for seed in [123, 124]:
            name = f"ddim_full_mmd_N{n}_s{seed}"
            des = sub(f"{ds}_design_{name}", "00:37:00", ds, f"{PY} {F}/scripts/design64.py --name {name} --n {n} --init ddim --objective mmd --family dss --seed {seed} --budget-s 1500")
            w = int(1.3 * (5 * 10000 * n * R + 90) + 120)
            us = ",".join(f"ctl_{name}:{n}@{s}+10000" for s in range(0, 50000, 10000))
            evals.append(sub(f"{ds}_eval_{name}", f"{w // 3600:02d}:{w % 3600 // 60:02d}:00", ds, f"{PY} {F}/scripts/shard_gen.py --stats {C}/stats/{ds} --units {us}", des))
    sub(f"{ds}_merge_constrained", "01:05:00", ds, f"{PY} {F}/scripts/merge_fid.py --stats {C}/stats/{ds}", ":".join(evals), gpu=False, kind="afterany")
open(f"{ROOT}/{C}/jobs.txt", "w").write("\n".join(LINES) + "\n")
print("\n".join(LINES))
