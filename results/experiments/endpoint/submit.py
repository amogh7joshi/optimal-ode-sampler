"""Submit the endpoint study (docs/cribs/DIRECTIVE_ENDPOINT.md) with sbatch dependencies; writes jobs.json (name -> job id).

python results/experiments/endpoint/submit.py --dry-run          # print every sbatch command, submit nothing
python results/experiments/endpoint/submit.py                    # submit (refuses to overwrite an existing jobs.json without --force)
python results/experiments/endpoint/submit.py --models edm2 --nfes 4,6 --seeds 123   # a subset

Per (model, NFE, seed, arm): train (GPU) -> post (afterok train: val10k FID + held-out MMD [+ A2 sensitivity]) and, for NFE in 4,6,10,
eval50k (afterok train). Exp B: ref10k (no deps) -> pick (CPU, afterok ref10k) -> ref50k (afterok pick).
All outputs under results/experiments/endpoint/: controls/ scores/ sens/ mmd/ expB/ logs/ (one log per job, --output = --error).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
E = "results/experiments/endpoint"
PY = "/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python"
MODELS = ("sit", "edm2")
NFES = (3, 4, 5, 6, 8, 10, 16)
SEEDS = (123, 124, 125)
ARMS = ("A1", "A2")
NFE_50K = (4, 6, 10)
TRAIN_MIN = {"sit": 42, "edm2": 36}  # 1.3 x (budget + ~1 min startup/val): SiT 30 min, EDM2 25 min (final_ours edm2 finB gpu_min 25.9)
CONV = {"sit": 1e-5, "edm2": 0.002}
EXPB_SIGMAS = {"edm2": "0.002,0.005,0.01,0.02,0.03,0.05", "sit": "0.00001,0.005,0.01,0.02,0.03,0.05"}  # user spec 2026-12-14
# Exp B walls (min), from edm2 val10k 312 s for 4 NFE x 9k (8.6 ms per NFE-sample) x 127 (edm2) / 250 (sit) NFE, 1.4x margin; SiT unmeasured.
EXPB_MIN = {("edm2", 10000): 300, ("sit", 10000): 600, ("edm2", 50000): 1320, ("sit", 50000): 2400}


def eval_min(nfe: int, count: int) -> int:
    """val10k / 50k eval wall: startup 2 min + 1.4 min per 10k per NFE (edm2 measured ~1.3), x1.3 margin."""
    return int(1.3 * (2 + 1.4 * nfe * count / 10000)) + 1


def post_min(nfe: int, arm: str) -> int:
    return eval_min(nfe, 10000) + (10 if arm == "A1" else 25)  # + held-out MMD n=1000 (+ A2 sensitivity n=256), unmeasured


class Sub:
    def __init__(self, dry: bool):
        self.dry, self.jobs, self.kinds, self.n = dry, {}, {}, 0

    def __call__(self, name: str, kind: str, cmds: list[str], minutes: int | str, gpu: bool = True, dep: str | None = None) -> str:
        t = minutes if isinstance(minutes, str) else str(minutes)
        script = "set -e; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; mkdir -p " + f"{E}/logs; " + "; ".join(cmds)
        args = ["sbatch", "--parsable", "-A", "fheide", "--nice=0", "-J", f"ep_{name}"[:60], "-t", t, "--cpus-per-task=8", "--mem=64G" if gpu else "--mem=16G",
                f"--output={E}/logs/{name}.log", f"--error={E}/logs/{name}.log"]
        if gpu:
            args += ["--gres=gpu:1", "--exclude=tiger-g06c1g4"]
        else:
            args += ["-p", "cpu"]
        if dep:
            args += [f"--dependency=afterok:{dep}", "--kill-on-invalid-dep=yes"]
        args += ["--wrap", script]
        self.n += 1
        self.kinds[kind] = self.kinds.get(kind, 0) + 1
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
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--nfes", default=",".join(map(str, NFES)))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--no-expB", action="store_true")
    ap.add_argument("--no-expA", action="store_true")
    a = ap.parse_args()
    models, nfes, seeds = a.models.split(","), [int(x) for x in a.nfes.split(",")], [int(x) for x in a.seeds.split(",")]
    jobs_path = ROOT / E / "jobs.json"
    if not a.dry_run and jobs_path.exists() and not a.force:
        sys.exit(f"{jobs_path} exists; use --force to overwrite")
    sub = Sub(a.dry_run)
    if not a.no_expA:
        for m in models:
            for n in nfes:
                for s in seeds:
                    for arm in ARMS:
                        name = f"{m}_N{n}_s{s}_{arm}"
                        ctl = f"{E}/controls/{name}.json"
                        train = f"{PY} scripts/train.py --model {m} --nfe {n} --seed {s} --space S2_full_history" + (" --fixed-endpoint" if arm == "A2" else "") + f" --out {ctl}"
                        t = sub(f"{name}_train", "train", [train], TRAIN_MIN[m])
                        post = [f"{PY} scripts/evaluate.py --model {m} --control {ctl} --noise val --count 10000 --out {E}/scores/{name}_val10k.json",
                                f"{PY} scripts/endpoint_sensitivity.py --model {m} --control {ctl} --n 1000 --out {E}/mmd/{name}.json"]  # J = held-out MMD, test[:1000]
                        if arm == "A2":
                            post.append(f"{PY} scripts/endpoint_sensitivity.py --model {m} --control {ctl} --n 256 --out {E}/sens/{name}.json")
                        sub(f"{name}_post", "post", post, post_min(n, arm), dep=t)
                        if n in NFE_50K:
                            sub(f"{name}_50k", "eval50k", [f"{PY} scripts/evaluate.py --model {m} --control {ctl} --out {E}/scores/{name}_50k.json"], eval_min(n, 50000), dep=t)
    if not a.no_expB:
        for m in models:
            ref = f"{PY} scripts/reference_endpoint.py --model {m} --count 10000 --noise val"
            r10 = sub(f"expB_{m}_10k", "expB_10k", [f"{ref} --sigmas {EXPB_SIGMAS[m]} --mmd-batches 10 --mmd-batch-size 32 --out {E}/expB/{m}_val10k"], EXPB_MIN[(m, 10000)])
            pk = sub(f"expB_{m}_pick", "expB_pick", [f"{PY} {E}/pick_sigma.py --model {m}"], "01:05:00", gpu=False, dep=r10)
            sub(f"expB_{m}_50k", "expB_50k", [f"{PY} scripts/reference_endpoint.py --model {m} --count 50000 --noise eval "
                                              f"--sigmas $(cat {E}/expB/{m}_sigmas50k.txt) --out {E}/expB/{m}_50k"], EXPB_MIN[(m, 50000)], dep=pk)
    print(f"{sub.n} jobs: {sub.kinds}", file=sys.stderr)
    if not a.dry_run:
        jobs_path.write_text(json.dumps(sub.jobs, indent=1))
        print(f"wrote {jobs_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
