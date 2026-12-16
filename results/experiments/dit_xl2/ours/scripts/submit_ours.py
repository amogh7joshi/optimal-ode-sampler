"""Gate (<=10 min) -> 12 designs (afterok gate) -> 5-shard 50k ADM evals of <name>_final (afterok design) -> one CPU score job (afterany evals). Writes ours/jobs.txt."""
import subprocess
from pathlib import Path

OURS = Path(__file__).resolve().parents[1]
ROOT = "/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments"
PY = "/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python"
R = "dit_xl2"
ENV = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
DESIGN_MIN = 38


def sbatch(name, minutes, cmd, dep=None, dep_kind="afterok", gpu=True, mem=64):
    log = OURS / "logs" / f"{name}.log"
    args = ["sbatch", "--parsable", "-A", "fheide", f"--mem={mem}G", "--cpus-per-task=8", f"--time={int(minutes)}", f"--job-name={name}", f"--output={log}", f"--error={log}"]
    if gpu:
        args += ["--gres=gpu:1", "--exclude=tiger-g06c1g4"]
    if dep:
        args.append(f"--dependency={dep_kind}:{dep}")
    args += ["--wrap", f"cd {ROOT} && {ENV} && " + (f"bash {cmd}" if cmd.endswith(".sh") else f"{PY} -u {cmd}")]
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def main():
    lines = []
    gate = sbatch("dit_ours_gate", 10, f"{R}/ours/scripts/gate.sh")
    lines.append(f"gate {gate} (10 min)")
    evals = []
    for n in (3, 4, 5, 6):
        for sd in (123, 124, 125):
            name = f"dit_mmdlast_N{n}_s{sd}"
            d = sbatch(f"d_{name}", DESIGN_MIN, f"{R}/ours/scripts/design_dit.py --name {name} --n {n} --seed {sd} --variants", gate)
            wall = 22 + 2 * (n - 3)
            g = [sbatch(f"g_{name}_final_{s}", wall, f"{R}/scripts/gen_arm_dit.py --arm ctl_{name}_final --shard {s} --adm", d) for s in range(5)]
            evals += g
            lines.append(f"{name} seed {sd} design {d} ({DESIGN_MIN} min) eval {' '.join(g)} ({wall} min each)")
    sc = sbatch("score_dit_ours", 150, f"{R}/scripts/score_dit.py", ":".join(evals), "afterany", gpu=False, mem=96)
    lines.append(f"score {sc} (150 min CPU, afterany evals)")
    (OURS / "jobs.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
