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


F = "edm_ffhq_afhq"
R = 0.00095


def main():
    lines = []
    for ds in ["ffhq", "afhqv2"]:
        evs = []
        for n in NFES:
            name = f"ddim_mmdlast_N{n}"
            env = f"DS={ds}"
            d = sbatch(f"{ds}_d_{name}", 37, f"{PY} {F}/scripts/design64.py --name {name} --n {n} --init ddim --objective mmd --budget-s 1500 --seed 123 --variants", mem=32, envs=env)
            units = ",".join(f"ctl_{name}_final:{n}@{s}+10000" for s in range(0, 50000, 10000))
            wall = int((1.3 * (90 + 5 * 10000 * n * R * 1.0) + 120) / 60) + 3
            ev = sbatch(f"{ds}_eval_{name}_final", wall, f"{PY} {F}/scripts/shard_gen.py --units {units} --stats {ROOT}/{F}/lastiter/stats/{ds}", d, mem=32, envs=env)
            evs.append(ev)
            lines.append(f"{ds} {name} seed 123 design {d} (37 min) eval {ev} ({wall} min)")
        m = sbatch(f"{ds}_merge_last", 65, f"{PY} {F}/scripts/merge_fid.py --stats {ROOT}/{F}/lastiter/stats/{ds}", ":".join(evs), mem=32, gpu=False, envs=f"DS={ds}")
        lines.append(f"{ds} merge {m} (65 min, afterok evals)")
    (LI / "jobs.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
