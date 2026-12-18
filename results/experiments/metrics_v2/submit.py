"""Submit the metrics_v2 scoring jobs: every method of Tables 1-3 at NFE 4, the reference solver (SiT, EDM2) and the real validation images.

python results/experiments/metrics_v2/submit.py [--dry]     (from a checkout of the code; results go to the main checkout)
Table 1 EDM2-S, Table 2 SiT-XL/2, Table 3 FlowDCN-XL, as in cfg_baselines/protocol.md. Baselines 1 seed, ours 3. Existing scores are skipped.
"""
import subprocess
import sys
from pathlib import Path

MAIN = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
OUT, HERE = MAIN / "metrics_v2", Path(__file__).resolve().parent
IMAGENET = "/scratch/gpfs/FHEIDE/data_original/imagenet"
SHARDS, SHARD = 5, 10000  # SiT reference: 250 network calls per sample


def jobs() -> list[tuple[str, str, str]]:
    """(name, wall, command)"""
    out = []
    evaluate = lambda model, what: f"scripts/evaluate.py --model {model} {what}"  # noqa: E731
    for model, wall in (("sit", "00:45:00"), ("flowdcn", "01:00:00")):
        cells = dict(euler="--solver ab1 --nfe 4", unipc3="--solver unipc3 --nfe 4", ab3="--solver ab3 --nfe 4",
                     dss=f"--control {MAIN}/cfg_baselines/step1/controls/{model}_4steps_dss_official_seed0.json")
        cells |= {f"ours_seed{s}": f"--control {MAIN}/final_ours/{model}/controls/B_N4_s{s}_ema.json" for s in (123, 124, 125)}
        out += [(f"{model}_{name}", wall, evaluate(model, what)) for name, what in cells.items()]
    cells = {name: f"--solver {name} --nfe 4" for name in ("euler", "dpmpp3m", "unipc3", "ipndm")}
    cells |= {f"ours_seed{s}": f"--control {MAIN}/final_ours/edm2/controls/finB_N4_s{s}_ema.json" for s in (123, 124, 125)}
    out += [(f"edm2_{name}", "00:50:00", evaluate("edm2", what)) for name, what in cells.items()]
    out += [(f"edm2_{m}", "01:15:00", f"results/experiments/metrics_v2/score_edm2_official.py --method {m}") for m in ("gits", "ld3", "amed", "gs", "gas")]
    out.append(("edm2_reference", "04:30:00", evaluate("edm2", "--solver reference")))
    out += [(f"{d}_validation", "00:45:00", f"scripts/score_images.py --dataset {d} --val {IMAGENET}/val --val-labels {IMAGENET}/val_labels/val.txt")
            for d in ("imagenet256", "imagenet512")]
    return out


def submit(name: str, wall: str, command: str, *options: str, out: Path | None = None) -> str | None:
    out = out or OUT / "scores" / f"{name}.json"
    if out.exists():
        return None
    log = OUT / "logs" / f"{name}.log"
    line = ["sbatch", "--parsable", "-J", f"mv2_{name}", "-t", wall, f"--output={log}", f"--error={log}", *options, str(HERE / "job.sbatch"), *command.split(), "--out", str(out)]
    if "--dry" in sys.argv:
        print(" ".join(line))
        return "0"
    job = subprocess.run(line, check=True, capture_output=True, text=True).stdout.strip()
    print(job, name, flush=True)
    return job


if __name__ == "__main__":
    ids = [submit(*job) for job in jobs()]
    if not (OUT / "scores/sit_reference.json").exists():
        packs = [OUT / f"parts/sit_reference_{k}.zip" for k in range(SHARDS)]
        parts = [submit(f"sit_reference_{k}", "03:00:00", f"scripts/evaluate.py --model sit --solver reference --no-dino --start-index {k * SHARD} --count {SHARD} --pack {p}",
                        out=p.with_suffix(".json")) for k, p in enumerate(packs)]
        wait = [f"--dependency=afterok:{':'.join(p for p in parts if p)}"] if any(parts) else []
        ids += parts + [submit("sit_reference", "00:45:00", "scripts/score_images.py --dataset imagenet256 --packs " + " ".join(map(str, packs)), *wait)]
    print(",".join(i for i in ids if i))
