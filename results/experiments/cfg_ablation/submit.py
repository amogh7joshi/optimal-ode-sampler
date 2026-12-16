"""Submit the CFG ablation A-C on SiT-XL/2 (docs/cribs/DIRECTIVE_CFG_ABLATION.md) with sbatch dependencies; writes jobs.json.

python results/experiments/cfg_ablation/submit.py --dry-run        # print every sbatch command and the job counts, submit nothing
python results/experiments/cfg_ablation/submit.py                  # submit (refuses to overwrite jobs.json without --force)
python results/experiments/cfg_ablation/submit.py --after-teacher JOBID   # train jobs wait for the teacher-data job

Cells: S2_full_history, CFG 1.0 / 1.375 / 2.0 / 3.0 (backbone sit_cfg<g>), NFE 4 / 6, objective mse / mmd, endpoint free /
fixed (A2: --fixed-endpoint, sigma_N = 1e-5), seeds 123-125: 96 controls. Same Euler start, Adam settings and 30-min budget
for every arm (src/shooting.py; train from scratch, no warm start).
Per control: train (GPU) -> eval (afterok train: evaluate.py FID-50k + FD-DINOv2 at each of the 4 CFGs with --guidance,
experiment C; the own-CFG one is A / B) and analyze (afterok train: scripts/analyze_control.py at the training CFG, test[:1000]).
Reuse (docs/cfg_ablation_audit.md, strict verdict "exact" for the src path): CFG 1.375 MMD free N4 / N6 = the historical
final_ours/sit/controls/B_N{4,6}_s{seed}_ema.json (no train job; eval + analyze run on them; --no-reuse retrains them).
Their known difference: final_flow normalised the loss by the init val MMD on 128 val samples, src on all 256.
Outputs under results/experiments/cfg_ablation/: controls/ scores/ analysis/ logs/ (one log per job, --output = --error).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
E = "results/experiments/cfg_ablation"
PY = "/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python"
CFGS = ("1.0", "1.375", "2.0", "3.0")
NFES = (4, 6)
OBJECTIVES = ("mse", "mmd")
ENDPOINTS = ("free", "fixed")
SEEDS = (123, 124, 125)
REUSE = "results/experiments/final_ours/sit/controls/B_N{n}_s{s}_ema.json"
DATA = ("calib_s123.pt", "calib_s124.pt", "calib_s125.pt", "val.pt", "test.pt", "bank.pt")
TRAIN_MIN = 42  # 30-min budget + model / DINO load + init and final val (endpoint/submit.py TRAIN_MIN sit)
EVAL_MIN = {4: 16, 6: 20}  # one FID-50k + FD-DINOv2 (audit: 927 s at N4 on one GPU; N6 ~1.25x)
ANALYZE_MIN = {4: 45, 6: 60}  # unmeasured: checks.sbatch times analyze_control on N4 and N6 (n = 1000)


def name_of(g: str, n: int, obj: str, ep: str, s: int) -> str:
    return f"g{g}_N{n}_{obj}_{ep}_s{s}"


def data_dir(g: str) -> Path:
    return ROOT / "data/training" / ("sit" if g == "1.375" else f"sit_cfg{g}")


class Sub:
    def __init__(self, dry: bool):
        self.dry, self.jobs, self.kinds, self.minutes, self.n = dry, {}, {}, {}, 0

    def __call__(self, name: str, kind: str, cmds: list[str], minutes: int, dep: str | None = None) -> str:
        script = "set -e; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; mkdir -p " + f"{E}/logs; " + "; ".join(cmds)
        args = ["sbatch", "--parsable", "-A", "fheide", "--nice=0", "-J", f"cfg_{name}"[:60], "-t", str(minutes), "--cpus-per-task=8", "--mem=64G",
                f"--output={E}/logs/{name}.log", f"--error={E}/logs/{name}.log", "--gres=gpu:1", "--exclude=tiger-g06c1g4"]
        if dep:
            args += [f"--dependency=afterok:{dep}", "--kill-on-invalid-dep=yes"]
        args += ["--wrap", script]
        self.n += 1
        self.kinds[kind] = self.kinds.get(kind, 0) + 1
        self.minutes[kind] = self.minutes.get(kind, 0) + minutes
        if self.dry:
            jid = f"DRY{self.n}"
            print(" ".join(a if " " not in a and ";" not in a else repr(a) for a in args))
        else:
            jid = subprocess.run(args, check=True, capture_output=True, text=True, cwd=ROOT).stdout.strip().split(";")[0]
        self.jobs[name] = jid
        return jid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite jobs.json")
    ap.add_argument("--cfgs", default=",".join(CFGS))
    ap.add_argument("--nfes", default=",".join(map(str, NFES)))
    ap.add_argument("--objectives", default=",".join(OBJECTIVES))
    ap.add_argument("--endpoints", default=",".join(ENDPOINTS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--eval-cfgs", default=",".join(CFGS), help="evaluation guidances of every control (experiment C)")
    ap.add_argument("--no-reuse", action="store_true", help="retrain CFG 1.375 MMD free N4/N6 instead of reusing final_ours B_*_ema")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--no-analyze", action="store_true")
    ap.add_argument("--after-teacher", help="job id of the teacher-data job; train jobs of CFGs whose data is missing wait for it")
    a = ap.parse_args()
    cfgs, nfes, seeds = a.cfgs.split(","), [int(x) for x in a.nfes.split(",")], [int(x) for x in a.seeds.split(",")]
    eval_cfgs = a.eval_cfgs.split(",")
    jobs_path = ROOT / E / "jobs.json"
    if not a.dry_run and jobs_path.exists() and not a.force:
        sys.exit(f"{jobs_path} exists; use --force to overwrite")
    missing = {g: [f for f in DATA if not (data_dir(g) / f).exists()] for g in cfgs}
    missing = {g: f for g, f in missing.items() if f}
    if missing and not a.after_teacher:
        sys.exit(f"teacher data missing {missing}; wait for it or pass --after-teacher JOBID")
    sub, reused = Sub(a.dry_run), {}
    for g in cfgs:
        model = f"sit_cfg{g}"
        for n in nfes:
            for obj in a.objectives.split(","):
                for ep in a.endpoints.split(","):
                    for s in seeds:
                        name = name_of(g, n, obj, ep, s)
                        if g == "1.375" and obj == "mmd" and ep == "free" and not a.no_reuse:
                            ctl, dep = REUSE.format(n=n, s=s), None
                            reused[name] = ctl
                        else:
                            ctl = f"{E}/controls/{name}.json"
                            train = (f"{PY} scripts/train.py --model {model} --nfe {n} --seed {s} --space S2_full_history --objective {obj}"
                                     + (" --fixed-endpoint" if ep == "fixed" else "") + f" --out {ctl}")
                            dep = sub(f"{name}_train", "train", [train], TRAIN_MIN, a.after_teacher if g in missing else None)
                        if not a.no_eval:
                            cmds = [f"[ -f {E}/scores/{name}_at{ge}.json ] || {PY} scripts/evaluate.py --model {model} --control {ctl} --guidance {ge} "
                                    f"--out {E}/scores/{name}_at{ge}.json" for ge in eval_cfgs]
                            sub(f"{name}_eval", "eval", cmds, int(1.3 * EVAL_MIN[n] * len(eval_cfgs)) + 5, dep)
                        if not a.no_analyze:
                            sub(f"{name}_analyze", "analyze", [f"{PY} scripts/analyze_control.py --model {model} --control {ctl} --out {E}/analysis/{name}.json"],
                                ANALYZE_MIN[n], dep)
    est = dict(train=sub.kinds.get("train", 0) * 33, eval=sum(EVAL_MIN[n] * len(eval_cfgs) for n in nfes) / len(nfes) * sub.kinds.get("eval", 0),
               analyze=sub.kinds.get("analyze", 0) * 18)
    print(f"{sub.n} jobs: {sub.kinds}; reused controls: {len(reused)}; wall limits (GPU-h): "
          f"{ {k: round(v / 60, 1) for k, v in sub.minutes.items()} }; expected GPU-h ~ { {k: round(v / 60, 1) for k, v in est.items()} } "
          f"(train ~33 min, eval {EVAL_MIN} min per CFG, analyze ~18 min unmeasured)", file=sys.stderr)
    if not a.dry_run:
        jobs_path.write_text(json.dumps(dict(jobs=sub.jobs, reused=reused), indent=1))
        print(f"wrote {jobs_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
