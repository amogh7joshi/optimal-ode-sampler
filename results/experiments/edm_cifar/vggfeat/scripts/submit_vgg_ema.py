"""Section N: (1) _ema evals of the last-iterate reruns (SiT, FlowDCN, CIFAR, FFHQ/AFHQ); (2) VGG16-feature MMD designs (CIFAR/FFHQ/AFHQ x N4/N6 x seeds 123/124) + _final evals. Writes jobs.txt."""
import subprocess
from pathlib import Path

V = Path(__file__).resolve().parents[1]
ROOT = "/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments"
PY = "/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python"
R = "."
E, F, S, FQ = f"{R}/edm_cifar", f"{R}/flowdcn", f"{R}/sit_xl2", f"{R}/edm_ffhq_afhq"
PP = f"PYTHONPATH={S}/scripts:{S}/bench/scripts:{S}/protocol_audit/scripts"
LOG = V / "logs"
LINES = []


def sbatch(name, minutes, cmd, dep=None, mem=64, gpu=True, envs=""):
    log = LOG / f"{name}.log"
    args = ["sbatch", "--parsable", "-A", "fheide", f"--mem={mem}G", "--cpus-per-task=8", f"--time={int(minutes)}", f"--job-name={name}", f"--output={log}", f"--error={log}"]
    if gpu:
        args += ["--gres=gpu:1", "--exclude=tiger-g06c1g4"]
    if dep:
        args.append(f"--dependency=afterok:{dep}")
    args += ["--wrap", f"cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 {envs} && {cmd}"]
    jid = subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()
    LINES.append(f"{name} {jid} ({minutes} min)")
    return jid


def sit_ema():
    gens = []
    for n in range(3, 7):
        for pre in ("", "sd2_", "sd3_"):
            name = f"g1375c4_s_mmdlast_{pre}N{n}"
            wall = int((1.3 * (465 + 27 * (n - 3)) + 120 + 59) / 60)
            gens += [sbatch(f"g_{name}_ema_{s}", wall, f"{PY} -u {S}/bench/scripts/gen_arm.py --arm ctl_{name}_ema --cfg 1.375 --cfg-all-channels --shard {s} --adm", envs="SIT_GUIDANCE=g1375c4") for s in range(5)]
    dep = ":".join(gens)
    sc = [sbatch(f"sit_ema_score{p}", 40, f"{PY} -u {S}/adm_eval/scripts/score_adm.py {p} 2 _ema_cfg", dep) for p in range(2)]
    sbatch("sit_ema_merge", 65, f"{PY} -u {E}/vggfeat/scripts/merge_sit_ema.py", ":".join(sc), mem=16, gpu=False)


def fdcn_ema():
    PAIR = {3: 26, 4: 28, 5: 30, 6: 32}
    ONE = {3: 14, 4: 15, 5: 16, 6: 17}
    gens = []
    for n in range(3, 7):
        for pre in ("", "sd2_", "sd3_"):
            name = f"fdcn_mmdlast_{pre}N{n}"
            g = f"{PY} -u {F}/scripts/gen_arm_fdcn.py --adm --arm ctl_{name}_ema"
            gens += [sbatch(f"g_{name}_ema_01", PAIR[n], f"{g} --shard 0 && {g} --shard 1", envs=PP), sbatch(f"g_{name}_ema_23", PAIR[n], f"{g} --shard 2 && {g} --shard 3", envs=PP),
                     sbatch(f"g_{name}_ema_4", ONE[n], f"{g} --shard 4", envs=PP)]
    sbatch("fdcn_ema_score", 40, f"{PY} -u {F}/scripts/score_fdcn.py", ":".join(gens), envs=PP)


def cifar_evals(names, tag):
    for name, n in names:
        wall = int((19 * n + 25 + 60) * 13 / 600) + 4
        sbatch(f"eval_{name}_{tag}", wall, f"{PY} -I {E}/scripts/run_arms.py --arms ctl_{name}_{tag}:{n}", mem=32)


def cifar_ema():
    cifar_evals([(f"s_mmdlast_{pre}N{n}", n) for n in range(3, 7) for pre in ("", "r2_", "r3_")], "ema")


def pixel64_evals(items, tag, stats):
    for ds in ("ffhq", "afhqv2"):
        evs = []
        for name, n in items:
            units = ",".join(f"ctl_{name}_{tag}:{n}@{s}+10000" for s in range(0, 50000, 10000))
            wall = int((1.3 * (90 + 5 * 10000 * n * 0.00095) + 120) / 60) + 3
            evs.append(sbatch(f"{ds}_eval_{name}_{tag}", wall, f"{PY} {FQ}/scripts/shard_gen.py --units {units} --stats {ROOT}/{stats}/{ds}", mem=32, envs=f"DS={ds}"))
        sbatch(f"{ds}_merge_{tag}", 65, f"{PY} {FQ}/scripts/merge_fid.py --stats {ROOT}/{stats}/{ds}", ":".join(evs), mem=32, gpu=False, envs=f"DS={ds}")


def pixel64_ema():
    for ds in ("ffhq", "afhqv2"):
        (Path(ROOT) / FQ / "lastiter_ema/stats" / ds).mkdir(parents=True, exist_ok=True)
    pixel64_evals([(f"ddim_mmdlast_N{n}", n) for n in range(3, 7)], "ema", f"{FQ}/lastiter_ema/stats")


def vgg():
    refs = [("", 123, f"{ROOT}/{E}/refs"), ("sd2_", 124, f"{E}/refs_off100000")]
    for n in (4, 6):
        for pre, sd, rf in refs:
            name = f"s_mmdvgg_{pre}N{n}"
            d = sbatch(f"d_{name}", 37, f"{PY} -I {E}/scripts/design_edm.py --name {name} --n {n} --init ddim --objective mmd --budget-s 1500 --mb 32 --seed {sd} --refs-dir {rf} --feat vgg --variants", mem=32)
            cifar_evals_dep(name, n, d)
    for ds in ("ffhq", "afhqv2"):
        (Path(ROOT) / E / "vggfeat/stats" / ds).mkdir(parents=True, exist_ok=True)
        evs = []
        for n in (4, 6):
            for pre, sd in (("", 123), ("sd2_", 124)):
                name = f"ddim_mmdvgg_{pre}N{n}"
                d = sbatch(f"{ds}_d_{name}", 37, f"{PY} {FQ}/scripts/design64.py --name {name} --n {n} --init ddim --objective mmd --budget-s 1500 --mb 32 --seed {sd} --feat vgg --variants", mem=32, envs=f"DS={ds}")
                units = ",".join(f"ctl_{name}_final:{n}@{s}+10000" for s in range(0, 50000, 10000))
                wall = int((1.3 * (90 + 5 * 10000 * n * 0.00095) + 120) / 60) + 3
                evs.append(sbatch(f"{ds}_eval_{name}_final", wall, f"{PY} {FQ}/scripts/shard_gen.py --units {units} --stats {ROOT}/{E}/vggfeat/stats/{ds}", d, mem=32, envs=f"DS={ds}"))
        sbatch(f"{ds}_merge_vgg", 65, f"{PY} {FQ}/scripts/merge_fid.py --stats {ROOT}/{E}/vggfeat/stats/{ds}", ":".join(evs), mem=32, gpu=False, envs=f"DS={ds}")


def cifar_evals_dep(name, n, d):
    wall = int((19 * n + 25 + 60) * 13 / 600) + 4
    sbatch(f"eval_{name}_final", wall, f"{PY} -I {E}/scripts/run_arms.py --arms ctl_{name}_final:{n}", d, mem=32)


if __name__ == "__main__":
    sit_ema()
    fdcn_ema()
    cifar_ema()
    pixel64_ema()
    vgg()
    (V / "jobs.txt").write_text("\n".join(LINES) + "\n")
    print("\n".join(LINES))
