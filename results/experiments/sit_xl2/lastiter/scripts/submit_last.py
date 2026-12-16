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


R = "sit_xl2"
SEEDS = [("", 123, "refs_calib.pt"), ("sd2_", 124, "refs_calib_off10.pt"), ("sd3_", 125, "refs_calib_off20.pt")]


def main():
    lines = []
    for n in NFES:
        for pre, sd, calib in SEEDS:
            name = f"g1375c4_s_mmdlast_{pre}N{n}"
            d = sbatch(f"d_{name}", 36, f"{PY} -u {R}/controlled/scripts/design2.py --name {name} --n {n} --init euler --objective mmd --bank teacher --budget-s 1800 --seed {sd} --calib {calib} --variants", envs="SIT_GUIDANCE=g1375c4")
            wall = int((1.3 * (465 + 27 * (n - 3)) + 120 + 59) / 60)
            g = [sbatch(f"g_{name}_final_{s}", wall, f"{PY} -u {R}/bench/scripts/gen_arm.py --arm ctl_{name}_final --cfg 1.375 --cfg-all-channels --shard {s} --adm", d, envs="SIT_GUIDANCE=g1375c4") for s in range(5)]
            lines.append(f"{name} seed {sd} design {d} (36 min) eval {' '.join(g)} ({wall} min each)")
    (LI / "jobs.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
