"""Last-iterate reruns at the headline recipe: design with --variants, then 50k eval of <name>_final only. Writes jobs.txt."""
import subprocess
from pathlib import Path

LI = Path(__file__).resolve().parents[1]
ROOT = "/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments"
PY = "/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python"
NFES = [3, 4, 5, 6]


def sbatch(name, minutes, cmd, dep=None, mem=64, gpu=True, envs=""):
    log = LI / "logs" / f"{name}.log"
    args = ["sbatch", "--parsable", "-A", "fheide", f"--mem={mem}G", "--cpus-per-task=8", f"--time={int(minutes)}", f"--job-name={name}", f"--output={log}", f"--error={log}"]
    if gpu:
        args += ["--gres=gpu:1", "--exclude=tiger-g06c1g4"]
    if dep:
        args.append(f"--dependency=afterok:{dep}")
    args += ["--wrap", f"cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 {envs} && {cmd}"]
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


E = "edm_cifar"
SEEDS = [("", 123, f"{ROOT}/{E}/refs"), ("r2_", 124, f"{E}/refs_off100000"), ("r3_", 125, f"{E}/refs_off200000")]


def main():
    lines = []
    for n in NFES:
        for pre, sd, refs in SEEDS:
            name = f"s_mmdlast_{pre}N{n}"
            d = sbatch(f"d_{name}", 37, f"{PY} -I {E}/scripts/design_edm.py --name {name} --n {n} --init ddim --objective mmd --budget-s 1500 --seed {sd} --refs-dir {refs} --variants", mem=32)
            wall = int((19 * n + 25 + 60) * 13 / 600) + 4
            ev = sbatch(f"eval_{name}_final", wall, f"{PY} -I {E}/scripts/run_arms.py --arms ctl_{name}_final:{n}", d, mem=32)
            lines.append(f"{name} seed {sd} design {d} (37 min) eval {ev} ({wall} min)")
    (LI / "jobs.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
