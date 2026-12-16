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


R = "."
F, S = f"{R}/flowdcn", f"{R}/sit_xl2"
PP = f"PYTHONPATH={S}/scripts:{S}/bench/scripts:{S}/protocol_audit/scripts"
SEEDS = [("", 123), ("sd2_", 124), ("sd3_", 125)]
PAIR = {3: 26, 4: 28, 5: 30, 6: 32}
ONE = {3: 14, 4: 15, 5: 16, 6: 17}


def main():
    lines = []
    for n in NFES:
        for pre, sd in SEEDS:
            name = f"fdcn_mmdlast_{pre}N{n}"
            d = sbatch(f"d_{name}", 36, f"{PY} -u {F}/scripts/design_fdcn.py --name {name} --n {n} --objective mmd --budget-s 1440 --seed {sd} --variants", envs=PP)
            G = f"{PY} -u {F}/scripts/gen_arm_fdcn.py --adm --arm ctl_{name}_final"
            jobs = [sbatch(f"g_{name}_final_01", PAIR[n], f"{G} --shard 0 && {G} --shard 1", d, envs=PP), sbatch(f"g_{name}_final_23", PAIR[n], f"{G} --shard 2 && {G} --shard 3", d, envs=PP),
                    sbatch(f"g_{name}_final_4", ONE[n], f"{G} --shard 4", d, envs=PP)]
            lines.append(f"{name} seed {sd} design {d} (36 min) eval {' '.join(jobs)} ({PAIR[n]}/{PAIR[n]}/{ONE[n]} min)")
    (LI / "jobs.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
