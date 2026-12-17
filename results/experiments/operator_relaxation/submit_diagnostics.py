"""Submit scripts/operator_diagnostic.py on every control of the operator-relaxation study (SiT-XL/2, CFG 1.375, test[:1000]).

python results/experiments/operator_relaxation/submit_diagnostics.py --dry-run
python results/experiments/operator_relaxation/submit_diagnostics.py --code WORKTREE   # code from WORKTREE, results in the main checkout

Controls (all trained from scratch from the Euler start, 30-min budget):
  S2 free endpoint, MMD:        final_ours/sit/controls/B_N{3,4,5,6,8}_s{seed}_ema.json
  S2 free endpoint, latent MSE: cfg_ablation/controls/g1.375_N{4,6}_mse_free_s{seed}.json; N 3, 5, 8: this folder's controls/ (submit_train.sh)
  S4, MMD:                      cfg_ablation/controls/g1.375_N{4,6}_mmd_S4_s{seed}.json
  S4, latent MSE:               this folder's controls/ (submit_train.sh)
  Euler start (untrained, the common initialisation; S2 point), N 3, 4, 5, 6, 8: written here to controls/
Validation (held-out descent test) on seed 123 of the N 4 / 6 cells. Jobs of controls still training wait for them (afterok, found
by job name opr_<name> in the queue). One log per job; writes jobs_<subdir>.json. Outputs in <subdir>/ (default diagnostics_jackknife; superseded:
diagnostics/ Frobenius only, diagnostics_statemetric/ without the jackknife standard error).
"""
import argparse
import json
import subprocess
import sys
import types
from pathlib import Path

MAIN = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
E = MAIN / "results/experiments/operator_relaxation"
X = MAIN / "results/experiments"
PY = "/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python"
SEEDS = (123, 124, 125)
VALIDATE = "scalar,channel_mix,ring_mix,circulant,dense"
DIAG_MIN = {3: 12, 4: 14, 5: 16, 6: 18, 8: 23}  # measured first pass 6.5 / 7.9 / 9 / 10.2 / 12.8 min (H100), +20% state metric, x 1.5
VALIDATE_MIN = {4: 60, 6: 85}  # 31 held-out J evaluations of 1000 samples (~1-1.5 min each at N 4 / 6)


def controls() -> list[dict]:
    out = []
    for s in SEEDS:
        for n in (3, 4, 5, 6, 8):
            out.append(dict(name=f"sit_{n}steps_mmd_s2_freeendpoint_seed{s}", nfe=n, seed=s, path=X / f"final_ours/sit/controls/B_N{n}_s{s}_ema.json"))
            mse = X / f"cfg_ablation/controls/g1.375_N{n}_mse_free_s{s}.json" if n in (4, 6) else E / f"controls/sit_{n}steps_latentmse_s2_freeendpoint_seed{s}.json"
            out.append(dict(name=f"sit_{n}steps_latentmse_s2_freeendpoint_seed{s}", nfe=n, seed=s, path=mse))
        for n in (4, 6):
            out.append(dict(name=f"sit_{n}steps_mmd_s4_seed{s}", nfe=n, seed=s, path=X / f"cfg_ablation/controls/g1.375_N{n}_mmd_S4_s{s}.json"))
            out.append(dict(name=f"sit_{n}steps_latentmse_s4_seed{s}", nfe=n, seed=s, path=E / f"controls/sit_{n}steps_latentmse_s4_seed{s}.json"))
    for n in (3, 4, 5, 6, 8):
        out.append(dict(name=f"sit_{n}steps_euler", nfe=n, seed=None, path=E / f"controls/sit_{n}steps_euler.json", euler=True))
    return out


def write_euler(path: Path, n: int, code: Path) -> None:
    """The S2 Euler / DDIM point on LatentFlow's uniform-t grid (no network needed)."""
    sys.path.insert(0, str(code / "src"))
    import backbones
    import control_spaces
    stand_in = types.SimpleNamespace(a0=backbones.LatentFlow.a0, a_end=backbones.LatentFlow.a_end, device="cpu")
    stand_in.grid = lambda m: backbones.LatentFlow.grid(stand_in, m)
    point = control_spaces.S2FullHistory.euler(stand_in, n, device="cpu")
    control_spaces.save(path, point, model="sit_cfg1.375", nfe=n, objective="none", note="Euler start, untrained")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", default=str(MAIN), help="checkout whose scripts/ and src/ the jobs run")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", help="comma-separated control names")
    ap.add_argument("--subdir", default="diagnostics_jackknife", help="output folder under the experiment folder")
    a = ap.parse_args()
    code = Path(a.code)
    queue = subprocess.run(["squeue", "-h", "-u", subprocess.run(["whoami"], capture_output=True, text=True).stdout.strip(), "-o", "%i %j"],
                           capture_output=True, text=True).stdout.split("\n")
    training = {j.removeprefix("opr_"): i for i, j in (ln.split() for ln in queue if ln.strip()) if j.startswith("opr_")}
    (E / "logs").mkdir(parents=True, exist_ok=True)
    jobs, only = {}, set(a.only.split(",")) if a.only else None
    for c in controls():
        if only and c["name"] not in only:
            continue
        if c.get("euler") and not c["path"].exists() and not a.dry_run:
            write_euler(c["path"], c["nfe"], code)
        dep = training.get(c["name"])
        if not c["path"].exists() and dep is None and not c.get("euler"):
            print(f"skip {c['name']}: no control and no training job", file=sys.stderr)
            continue
        val = c["seed"] == 123 and c["nfe"] in VALIDATE_MIN
        minutes = DIAG_MIN[c["nfe"]] + (VALIDATE_MIN[c["nfe"]] if val else 0)
        cmd = (f"cd {code} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && {PY} scripts/operator_diagnostic.py --model sit_cfg1.375 "
               f"--control {c['path']} --out {E}/{a.subdir}/{c['name']}.json" + (f" --validate {VALIDATE}" if val else ""))
        args = ["sbatch", "--parsable", "-A", "fheide", "--nice=0", "-J", f"oprd_{c['name']}"[:60], "-t", str(minutes), "--cpus-per-task=8",
                "--mem=16G", "--gres=gpu:1", "--exclude=tiger-g06c1g4", f"--output={E}/logs/{a.subdir}_{c['name']}.log", f"--error={E}/logs/{a.subdir}_{c['name']}.log"]
        if dep:
            args += [f"--dependency=afterok:{dep}", "--kill-on-invalid-dep=yes"]
        args += ["--wrap", cmd]
        if a.dry_run:
            print(" ".join(args[:-1]), repr(cmd))
            continue
        jobs[c["name"]] = subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip().split(";")[0]
    if not a.dry_run:
        path = E / f"jobs_{a.subdir}.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps({**old, **jobs}, indent=1))
        print(",".join(jobs.values()))
    print(f"{len(jobs)} jobs", file=sys.stderr)


if __name__ == "__main__":
    main()
